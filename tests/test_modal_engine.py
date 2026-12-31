"""Exercise both image entrypoints with fake training processes and local mounts."""
import ast
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
from unittest import TestCase
from unittest.mock import patch
import zipfile

import jobs
import presets
import training
from cloud import modal_train


def config(engine="anima"):
    weights = training.MOSS_MODAL_FILES if engine == "moss" else dict(
        pretrained_model_name_or_path="anima/base.safetensors", vae="anima/vae.safetensors",
        qwen3="anima/qwen.safetensors")
    return jobs.normalize(dict(provider="modal", engine=engine, model_ref="lora-models",
                               data_ref="local/selection_1", **weights))


class ModalEngineChecks(TestCase):
    def test_anima_activation_budget_in_preview(self):
        c = config()
        for gpu, batch, width, height, count in (
            ("L40S", 4, 1024, 0, 14), ("L40S", 8, 1024, 0, 5),
            ("L40S", 8, 1024, 768, 8), ("L40S", 8, 768, 0, 12),
            ("A100-40GB", 4, 1024, 0, 11), ("A10", 4, 1024, 0, 4),
            ("L4", 8, 1024, 0, 0), ("L4", 1, 512, 0, 14),
        ):
            with self.subTest(gpu=gpu, batch=batch, width=width, height=height):
                c["modal"]["gpu"] = gpu
                c.update(train_batch_size=batch, resolution=width, height=height)
                preview = jobs.preview(c)
                self.assertEqual(preview["anima_tail_blocks"], count)
                self.assertNotIn("anima_tail_blocks", preview["toml"])
        self.assertNotIn("anima_tail_blocks", jobs.preview(jobs.defaults()))
        self.assertNotIn("anima_tail_blocks", jobs.preview(config("moss")))

    def test_incompatible_settings_skip_activation_retention(self):
        c = config()
        c["modal"]["gpu"] = "L40S"
        for settings in (dict(gradient_checkpointing=False), dict(cache_latents=False),
                         dict(cache_text_encoder_outputs=False), dict(blocks_to_swap=2),
                         dict(cpu_offload_checkpointing=True), dict(unsloth_offload_checkpointing=True)):
            with self.subTest(settings=settings):
                self.assertEqual(jobs.preview(c | dict(advanced=settings))["anima_tail_blocks"], 0)

    def test_preview_and_presets_keep_resources_but_drop_local_selection(self):
        for engine in ("anima", "moss"):
            c = config(engine)
            c.update(data_zip=True, train_data_dir="private.zip")
            c["modal"].update(gpu="A100-40GB", memory_gib=48)
            p = jobs.preview(c)
            self.assertEqual(p["missing"], [])
            self.assertNotIn("local/", str(p["sources"]))
            self.assertNotIn("kaggle", p["toml"])
            settings = tomllib.loads(p["toml"])
            self.assertEqual(settings["mixed_precision"], "bf16")
            if engine == "moss":
                self.assertEqual((settings["save_every_n_steps"], settings["keep_last"]), (10, 3))
                self.assertEqual(jobs._settings(jobs.normalize(dict(engine="moss")))["save_every_n_steps"], 0)
            self.assertEqual(settings["qwen3"], "/models/" + c["qwen3"])
            text = presets.dumps(c)
            self.assertNotIn("selection_1", text)
            self.assertNotIn("private.zip", text)
            self.assertEqual(presets.loads(text), dict(c, data_ref="", train_data_dir=".", data_zip=False))
        self.assertEqual(jobs._settings(jobs.defaults())["mixed_precision"], "fp16")
        with self.assertRaises(ValueError):
            jobs.preview(dict(advanced={"mixed_precision": "bf16"}))

    def test_incompatible_hardware_or_foreign_mount_rejected(self):
        c = config()
        for changes in (dict(num_gpus=2), dict(modal=dict(c["modal"], gpu="A100-80GB")),
                        dict(modal=dict(c["modal"], cpu=False)), dict(modal=dict(c["modal"], memory_gib=256)),
                        dict(engine="sdxl"), dict(advanced={"mixed_precision": "fp16"}),
                        dict(advanced={"resume": "me/old/state"}), dict(vae_ref="me/w"),
                        dict(qwen3="../secret.safetensors"), dict(data_ref="me/training")):
            with self.subTest(changes), self.assertRaises(ValueError):
                jobs.preview(c | changes)
        with self.assertRaises(ValueError):
            jobs.preview(config("moss") | training.MOSS_FILES)

    def setUp(self):
        self.root = root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("subprocess.check_output", return_value=""))
        self.enterContext(patch.object(Path, "cwd", return_value=root))
        self.enterContext(patch.object(Path, "symlink_to", lambda dst, src: dst.write_bytes(src.read_bytes())))
        (root / "configs").mkdir()
        (root / "scripts").mkdir()
        self.out, self.ckpt = root / "output", root / "checkpoint"

    def launch(self, cfg, run):
        paths = {}
        for key, (_, rel) in jobs._inputs(cfg).items():
            p = self.root / rel
            paths[key] = str(p)
            if key == "IMAGE_DIR":
                if cfg["data_zip"]:
                    with zipfile.ZipFile(p, "w") as z:
                        z.writestr("3_high/example.png", "image")
                        z.writestr("3_high/example.txt", "caption")
                else:
                    (p / "example.png").touch()
                    (p / "example.txt").write_text("caption")
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
        with patch.object(modal_train, "_run", side_effect=run):
            modal_train.train(cfg, jobs._plan(cfg), paths, self.out, self.ckpt)

    def test_moss_uses_bf16_recipe_and_separate_checkpoints(self):
        cfg = config("moss")
        cfg.update(data_zip=True, train_data_dir="data.zip", train_batch_size=4, advanced={"save_every_n_steps": 4})
        run_dir = self.ckpt / "lora/my_lora"
        calls = []

        def run(args, **kwargs):
            calls.append(args)
            if args[2] == "scripts/train/moss.py":
                (run_dir / "export").mkdir()
                (run_dir / "export/my_lora-comfy.safetensors").write_bytes(b"adapter")
                (run_dir / "checkpoints").mkdir()

        self.launch(cfg, run)
        self.assertEqual([args[2] for args in calls[:3]],
                         ["scripts/data/cache_text.py", "scripts/data/cache_latents.py", "scripts/train/moss.py"])
        source = (self.root / "configs/user/studio.py").read_text("utf8")
        self.assertIn("recipes_lora_24g_bf16.py", source)
        values = {node.targets[0].id: ast.literal_eval(node.value)
                  for node in ast.parse(source).body if isinstance(node, ast.Assign)}
        self.assertEqual((values["PRECISION"], values["TEXT_ENCODE"]["dtype"], values["VAE_DTYPE"]),
                         ("bf16", "bf16", "fp32"))
        self.assertEqual((values["FP16_FIX"], values["SAVE_EVERY"]), ("none", 4))
        self.assertEqual((values["BATCH_SIZE"], values["GRAD_ACC"]), (4, 1))
        self.assertTrue((self.out / "lora/my_lora/export/my_lora-comfy.safetensors").is_file())
        self.assertFalse((self.out / "lora/my_lora/checkpoints").exists())

    def test_anima_bf16_single_gpu_and_durable_intermediates(self):
        c = config()
        c["advanced"]["log_with"] = "wandb"

        def run(args, *, env, **kwargs):
            self.assertEqual(env["ACCELERATE_MIXED_PRECISION"], "bf16")
            folder = args[-1].parent
            self.assertEqual(folder, self.ckpt / "lora/my_lora")
            (folder / "my_lora-000001.safetensors").write_bytes(b"checkpoint")
            (folder / "my_lora.safetensors").write_bytes(b"adapter")

        self.launch(c, run)
        folder = self.out / "lora/my_lora"
        self.assertEqual((folder / "my_lora.safetensors").read_bytes(), b"adapter")
        self.assertFalse((folder / "my_lora-000001.safetensors").exists())
        text = (folder / "train.toml").read_text("utf8")
        self.assertNotIn("selection_1", text)
        settings = tomllib.loads(text)
        self.assertTrue(settings["save_state"])
        self.assertEqual(settings["mixed_precision"], "bf16")
        self.assertEqual(presets.loads(text), dict(c, data_ref=""))
        with self.assertRaisesRegex(RuntimeError, "阻止重复训练"):
            self.launch(c, run)
