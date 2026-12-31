"""Offline checks: no credentials, remote submissions, model files or GPU required."""
import json
import re
import zipfile
from datetime import timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tomllib
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import env_pack
import jobs
import presets
from cloud.checkpoint_publish import checkpoint_publisher


def dataset(ref):
    paths = {"me/photos": ["char/1.png", "char/1.txt"],
             "me/weights": ["model.safetensors", "vae.safetensors"],
             "me/text": ["qwen.safetensors"]}
    return [{"path": name, "bytes": 1} for name in paths[ref]]


class JobChecks(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.api = Mock()
        self.api.get_config_value.return_value = "me"
        self.api.quota_view.return_value.gpu_quota = SimpleNamespace(
            time_used=timedelta(hours=1), total_time_allowed=timedelta(hours=3),
            time_reserved=timedelta(minutes=5))
        self.api.kernels_push.return_value = SimpleNamespace(
            version_number=1, error="", invalid_dataset_sources=[], invalid_kernel_sources=[])
        self.api.kernels_status.return_value = SimpleNamespace(
            status=SimpleNamespace(name="RUNNING"), failure_message="")
        self.enterContext(patch.dict(sys.modules, {
            "kaggle": SimpleNamespace(api=self.api), "assets": SimpleNamespace(source_files=dataset)}))
        self.enterContext(patch.object(jobs, "JOBS", self.base / "jobs"))
        self.cfg = jobs.defaults() | dict(use_pack=False, data_ref="me/photos", train_data_dir="char",
            model_ref="me/weights", pretrained_model_name_or_path="model.safetensors", vae="vae.safetensors",
            qwen3_ref="me/text", qwen3="qwen.safetensors", output_name="角色_1",
            train_batch_size=3, network_alpha=12, optimizer_type="AdamW8bit", lr_scheduler="cosine", seed=0)

    def test_legacy_preset_and_job_match_current_submission(self):
        old = dict(data_ref="me/photos", image_dir="char", model_ref="me/weights", model="model.safetensors",
                   vae="vae.safetensors", qwen3_ref="me/text", qwen3="qwen.safetensors", output_name="角色_1",
                   rank=16, alpha=12, repeats=1, epochs=5, batch_size=3, optimizer="AdamW8bit",
                   scheduler="cosine", seed=0)
        self.assertEqual(jobs.normalize(old), self.cfg)
        with self.assertRaisesRegex(ValueError, "冲突"):
            jobs.normalize(old | {"network_dim": 32})
        legacy = {k: v for k, v in self.cfg.items() if k not in jobs.ALIASES.values()} | old
        jobs._save(dict(ref="me/legacy", engine="anima", version=1, cfg=legacy, state="RUNNING", created=""))
        with self.assertRaisesRegex(ValueError, "同一配置"):
            jobs.submit(self.cfg)
        self.api.kernels_push.assert_not_called()

    def test_repeat_folders_and_wrapped_zip(self):
        names = ["外层/" + g + "/1." + ext for g in ("1_low", "3_high") for ext in ("png", "txt")]
        choice = jobs.training_choices(names, ".txt", False)[0]
        self.assertEqual(choice["count"], 2)
        self.assertEqual([g["repeats"] for g in choice["groups"]], [1, 3])
        root = self.base / "datasets" / "me"
        photos = root / "photos"
        for name in names:
            f = photos / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("sample")
        with zipfile.ZipFile(photos / "data.zip", "w") as z:
            for name in names:
                z.write(photos / name, name)
        for ref in ("me/weights", "me/text"):
            for row in dataset(ref):
                f = root / ref.split("/")[1] / row["path"]
                f.parent.mkdir(parents=True, exist_ok=True)
                f.touch()
        def entries(ref):
            if ref == "me/photos":
                return [{"path": n} for n in names + ["data.zip"]]
            return dataset(ref)
        self.enterContext(patch("assets.source_files", entries))
        self.enterContext(patch("tempfile.tempdir", str(self.base)))
        for zipped in (False, True):
            cfg = jobs.normalize(self.cfg | dict(
                train_data_dir="data.zip" if zipped else choice["path"], data_zip=zipped,
                data_groups=[] if zipped else choice["groups"], dataset_repeats=9,
                advanced={"cache_latents": True, "cache_latents_to_disk": True}))
            self.assertEqual(jobs._check_sources(cfg), 0 if zipped else 2)
            cells = {c.id:c.source for c in jobs._generate(cfg, "me/repeats")[0].cells}
            scope = dict()
            exec(cells["parameters"].replace('"/kaggle/input"', repr(str(self.base))), scope)
            exec(cells["inspect"], scope)
            self.addCleanup(scope["cleanup_training_zip"])
            scope["check_inputs"]()
            exec(cells["train"].split("\nif RUN_TRAINING:",1)[0], scope)
            scope["prepare_run"](self.base)
            subsets = tomllib.loads((self.base / "dataset.toml").read_text("utf8"))["datasets"][0]["subsets"]
            self.assertEqual([g["num_repeats"] for g in subsets], [1,3])
            self.assertEqual([Path(g["image_dir"]).name for g in subsets], ["1_low","3_high"])
            for g in subsets:
                self.assertTrue((Path(g["image_dir"]) / "1.txt").exists())
        names.remove("外层/3_high/1.txt")
        with self.assertRaisesRegex(ValueError, "缺少标签"):
            jobs._check_sources(self.cfg | dict(train_data_dir=choice["path"], data_groups=choice["groups"]))

    def test_training_and_gpu_metrics_live_and_completed(self):
        data = ['LORA_TB {"step":2,"values":{"loss":0.3,"bad":NaN}}',
                'LORA_TB {"step":1,"values":{"loss":1}}',
                'LORA_TB {"step":2,"values":{"loss":0.2,"lr":0.001}}',
                'LORA_TB {invalid}',
                'LORA_GPU {"step":5,"values":{"0/power":65.2,"1/power":null}}',
                'LORA_GPU {"step":0,"values":{"0/power":0,"1/power":18}}']
        events = [{"data": line} for line in data] + [{"data":"filler" * 28000}]
        self.api.kernels_logs_stream.return_value = iter(events)
        charts = {"LORA_TB ": {}, "LORA_GPU ": {}}
        jobs._follow("me/job/1", jobs.deque(maxlen=1), charts)
        self.assertEqual(charts["LORA_TB "], {"loss": {1:1,2:0.2}, "lr": {2:0.001}})
        self.assertEqual(charts["LORA_GPU "], {"0/power": {0:0,5:65.2}, "1/power": {0:18}})
        self.api.kernels_logs.return_value = json.dumps(events)
        with patch.object(jobs, "_lookup", return_value=dict(engine="anima", state="COMPLETE",
                                                           ref="me/job", version=1)):
            self.assertEqual(jobs.metrics("me/job")["series"]["loss"], [(1,1),(2,0.2)])
            self.api.kernels_logs.assert_called_once_with("me/job/1")
            self.assertEqual(jobs.metrics("me/job", "LORA_GPU ")["series"],
                             {"0/power": [(0,0),(5,65.2)], "1/power": [(0,18)]})

    def test_gpu_samples_hidden_in_live_and_completed_logs(self):
        sample = 'LORA_GPU {"step":5,"values":{"0/power":65.2}}'
        events = [{"data": "start\n" + sample + "\n"}, {"data": sample},
                  {"data": "step 2/20" + sample}, {"data": "warning"}]
        self.api.kernels_logs_stream.return_value = iter(events)
        lines, charts = jobs.deque(maxlen=3), {"LORA_GPU ": {}}
        jobs._follow("me/job/1", lines, charts)
        self.assertEqual(list(lines), ["start", "step 2/20", "warning"])
        self.assertEqual(charts["LORA_GPU "]["0/power"], {5: 65.2})
        self.api.kernels_logs.return_value = json.dumps(events)
        with patch.object(jobs, "_lookup", return_value=dict(engine="anima", state="COMPLETE", ref="me/job", version=1)):
            self.assertEqual(jobs.logs("me/job"), "start\nstep 2/20\nwarning")

    def test_generated_notebook_matches_preview(self):
        self.enterContext(patch.object(env_pack, "status", return_value={"ready": True}))
        for engine in ("sdxl", "anima"):
            with self.subTest(engine=engine):
                plan = jobs.preview(self.cfg | {"engine": engine, "use_pack": engine == "anima"})
                cfg = plan["cfg"]
                nb, meta = jobs._generate(cfg, "me/test-job", count=1, timeout_seconds=3600)
                self.assertTrue(meta["is_private"] and meta["enable_gpu"])
                expected_sources = {r for r, _ in jobs._inputs(cfg).values()}
                if cfg["use_pack"]:
                    expected_sources.add(f"me/lora-next-runtime-{env_pack._key(nb)}")
                self.assertEqual(set(meta["dataset_sources"]), expected_sources)
                self.assertEqual(meta["kernel_sources"], [])
                cells = {cell.id: cell.source for cell in nb.cells}
                self.assertEqual("PACK_REF =" in cells["provision"], cfg["use_pack"])
                self.assertEqual('"pip", "install"' in cells["provision"], not cfg["use_pack"])
                self.assertEqual('engine.install_commands' in cells["provision"], not cfg["use_pack"])
                self.assertIn("{BATCH_SIZE}", cells["inspect"])
                root = self.base / engine
                for name, (ref, rel) in jobs._inputs(cfg).items():
                    mount = root / "datasets" / ref if engine == "anima" else root / ref.split("/")[1]
                    target = mount / rel
                    if name == "IMAGE_DIR":
                        target.mkdir(parents=True)
                        (target / "1.png").touch()
                        (target / "1.txt").touch()
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.touch()
                scope = {}
                exec(cells["parameters"].replace('"/kaggle/input"', repr(str(root))), scope)
                self.assertIs(scope["RUN_TRAINING"], True)
                self.assertEqual(scope["STUDIO_CONFIG"], cfg)
                self.assertEqual(scope["STUDIO_COUNT"], 1)
                self.assertEqual(scope["STUDIO_TIMEOUT_SECONDS"], 3600)
                exec(cells["inspect"].replace('"/kaggle/working"', repr(str(root))), scope)
                # Execute only config creation. No subprocess invocation or training.
                prepare, launch = cells["train"].split("\nif RUN_TRAINING:", 1)
                self.assertIn('run([PYTHON, entry, "--config_file", config_path])', launch)
                self.assertEqual("start_weight_stage(PATHS)" in cells["provision"], engine == "anima")
                exec(prepare, scope)
                scope["PRECISION"] = "fp16"
                path = scope["prepare_run"](root)
                self.assertEqual(presets.loads(path.read_text(encoding="utf-8")), cfg)
                train = tomllib.loads(path.read_text(encoding="utf-8"))
                data = tomllib.loads((root / "dataset.toml").read_text(encoding="utf-8"))
                expected = tomllib.loads(plan["toml"])
                self.assertEqual(train.keys(), expected.keys())
                for k, v in jobs._settings(cfg).items():
                    self.assertEqual(train[k], v)
                self.assertEqual("qwen3" in train, engine == "anima")
                self.assertEqual(train["network_alpha"], 12)
                self.assertEqual(train["train_batch_size"], 3)
                self.assertEqual(data["datasets"][0]["batch_size"], 3)
                self.assertEqual(data["datasets"][0]["subsets"][0]["image_dir"], scope["IMAGE_DIR"])

    def test_partial_presets_and_preflight_rejections(self):
        self.assertTrue(jobs.preview({})["missing"])
        for invalid in ({"pretrained_model_name_or_path": "../x.safetensors"}, {"train_data_dir": "/tmp"},
                        {"use_pack": "false"}, {"max_train_epochs": True}, {"train_batch_size": 0},
                        {"lr_scheduler": "__import__"}, {"data_ref": "me/a/b"},
                        {"seed": 2**32}, {"learning_rate": float("nan")}, {"pretrained_model_name_or_path": ""},
                        {"pretrained_model_name_or_path": "not-present.safetensors"}, {"train_data_dir": "."},
                        {"output_name": "x\nraise Exception()"}):
            with self.subTest(invalid), self.assertRaises(ValueError):
                jobs.submit(self.cfg | invalid)
        with patch.object(env_pack, "status", return_value={"ready": False}), self.assertRaises(ValueError):
            jobs.submit(self.cfg | {"use_pack": True})
        self.api.quota_view.return_value.gpu_quota.time_reserved = timedelta(hours=2)
        with self.assertRaises(ValueError):
            jobs.submit(self.cfg)
        self.api.kernels_push.assert_not_called()

    def test_dual_gpu_launch_and_runtime_files(self):
        self.enterContext(patch.object(env_pack, "status", return_value={"ready": True}))
        for n in (1, 2):
            with self.subTest(cards=n):
                a = dict(lora_type="tlora", tlora_min_rank=3, gradient_accumulation_steps=4,
                         enable_preview=True, positive_prompts="blue sky", negative_prompts="rain",
                         save_every_n_epochs="", save_every_n_steps=25, cache_latents_to_disk=True,
                         prefer_json_caption=True, optimizer_args_custom=["weight_decay=0.1"],
                         ui_custom_params="max_grad_norm = 0.5", caption_tag_dropout_rate=0)
                c = self.cfg | dict(num_gpus=n, height=1024, advanced=a, optimizer_type="Prodigy", use_pack=True,
                                    checkpoint_sync=False)
                plan = jobs.preview(c)
                nb, meta = jobs._generate(c, "me/test-job")
                self.assertFalse(meta["enable_internet"])
                cells = {cell.id: cell.source for cell in nb.cells}
                self.assertNotIn('CUDA_VISIBLE_DEVICES="0"', cells["provision"])
                self.assertIn("len(DEVICES) < NUM_GPUS", cells["preflight"])
                root = self.base / f"run-{n}"
                for name, (ref, rel) in jobs._inputs(c).items():
                    target = root / "datasets" / ref / rel
                    if name == "IMAGE_DIR":
                        target.mkdir(parents=True)
                        (target / "1.png").touch()
                        (target / "1.json").write_text('{"tags":["blue","sky"]}')
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.touch()
                scope = {}
                exec(cells["parameters"].replace('"/kaggle/input"', repr(str(root))), scope)
                exec(cells["inspect"].replace('"/kaggle/working"', repr(str(root))), scope)
                calls = []
                def fake_run(cmd):
                    calls.append(cmd)
                    (cmd[-1].parent / "out.safetensors").touch()
                scope.update(run=fake_run, GPU="T4", PYTHON="python", PRECISION="fp16", ENV={},
                             REPO=root, weight_stage=None)
                with patch("tempfile.tempdir", str(root)):
                    exec(cells["train"], scope)
                self.assertEqual(len(calls), 1)
                self.assertEqual("--multi_gpu" in calls[0], n == 2)
                if n == 2:
                    self.assertEqual(calls[0][calls[0].index("--num_processes")+1], "2")
                else:
                    self.assertEqual(scope["ENV"]["CUDA_VISIBLE_DEVICES"], "0")
                path = calls[0][-1]
                train = tomllib.loads(path.read_text(encoding="utf8"))
                data = tomllib.loads((path.parent / "dataset.toml").read_text(encoding="utf8"))
                self.assertEqual(data["datasets"][0]["resolution"], [768, 1024])
                image_dir = Path(data["datasets"][0]["subsets"][0]["image_dir"])
                self.assertEqual((image_dir / "1.txt").read_text(), "blue, sky")
                self.assertEqual(train["network_module"], "networks.tlora_anima")
                self.assertEqual(train["tlora_min_rank"], 3)
                self.assertNotIn("save_every_n_epochs", train)
                self.assertEqual(train["save_every_n_steps"], 25)
                self.assertEqual(train["max_grad_norm"], 0.5)
                self.assertEqual(train["optimizer_args"][-1], "weight_decay=0.1")
                self.assertEqual(Path(train["sample_prompts"]).read_text(encoding="utf8").strip(), plan["prompt"])
                self.assertIn("blue sky --n rain", plan["prompt"])
                self.assertEqual(train.keys(), tomllib.loads(plan["toml"]).keys())

    def test_branches_extra_inputs_and_rejections(self):
        a = dict(network_module="networks.dylora", dylora_unit=8, sdxl_prediction_type="v_prediction",
                 enable_base_weight=True, base_weights="other/loras/base.safetensors",
                 base_weights_multiplier="0.7", network_weights="me/loras/old.safetensors",
                 reg_data_dir="me/reg/regular", resume="me/state/last", enable_preview=False,
                 positive_prompts="hidden", lycoris_algo="lokr", lokr_factor=4)
        c = self.cfg | dict(engine="sdxl", advanced=a)
        plan = jobs.preview(c)
        settings = tomllib.loads(plan["toml"])
        self.assertTrue(settings["v_parameterization"])
        self.assertEqual(settings["network_args"], ["unit=8"])
        self.assertNotIn("sample_prompts", settings)
        self.assertNotIn("lokr_factor", settings)
        self.assertEqual(settings["base_weights_multiplier"], [0.7])
        self.assertEqual(settings["base_weights"], ["/kaggle/input/datasets/other/loras/base.safetensors"])
        self.assertTrue(tomllib.loads(plan["dataset_toml"])["datasets"][0]["subsets"][1]["is_reg"])
        self.assertTrue({"other/loras", "me/loras", "me/reg", "me/state"} <= set(plan["sources"]))
        for bad in [dict(num_gpus=3), dict(advanced={"shuffle_caption": True}),
                    dict(advanced={"network_weights": "me/a/../bad"}), dict(advanced={"wandb_api_key": "x"}),
                    dict(advanced={"lora_type": "vera"}), dict(advanced={"color_aug": True}),
                    dict(advanced={"vae_chunk_size": 3}), dict(advanced={"mixed_precision": "bf16"}),
                    dict(advanced={"ui_custom_params": 'output_dir = "/tmp"'}),
                    dict(advanced={"log_with": "other"})]:
            with self.subTest(bad), self.assertRaises(ValueError):
                jobs.preview(self.cfg | bad)

    def test_private_dataset_required_and_reused(self):
        key = env_pack._key(env_pack.nbformat.read(env_pack.TEMPLATE, 4))
        _, dataset_ref = env_pack._identity(key)
        item = {"ref": dataset_ref, "private": False}
        files = [{"path": f"core-{key}.pack"}]
        with patch.dict(sys.modules, {"assets": SimpleNamespace(
                list_sources=lambda: [item], source_files=lambda _: files)}):
            self.assertEqual(env_pack.build()["state"], "CONFLICT")
            item["private"] = True
            self.api.dataset_status.return_value = "processing"
            self.assertFalse(env_pack.build()["ready"])
            self.api.dataset_status.return_value = "ready"
            self.assertEqual(env_pack.build()["state"], "CONFLICT")
            files.append({"path": "env-manifest.json"})
            self.assertTrue(env_pack.build()["ready"])
        self.api.kernels_push.assert_not_called()

    def test_cpu_builder_has_no_training_inputs(self):
        template = env_pack.nbformat.read(env_pack.TEMPLATE, 4)
        key = env_pack._key(template)
        ref, dataset_ref = env_pack._identity(key)
        absent = env_pack._result(ref, dataset_ref, "ABSENT", "")
        with patch.object(env_pack, "status", return_value=absent), patch.object(env_pack, "ROOT", self.base):
            self.assertEqual(env_pack.build()["state"], "QUEUED")
        folder = Path(self.api.kernels_push.call_args.args[0])
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"] and meta["enable_internet"])
        self.assertFalse(meta["enable_gpu"] or meta["enable_tpu"])
        self.assertFalse(meta["dataset_sources"] or meta["kernel_sources"])
        nb = env_pack.nbformat.read(folder / meta["code_file"], 4)
        self.assertIn('OWNER = "me"', nb.cells[1].source)
        self.assertIn("public=False", nb.cells[-1].source)
        for cell in nb.cells[1:]:
            compile(cell.source, cell.id, "exec")

    def test_original_notebook_follows_latest(self):
        template = self.base / "template"
        template.mkdir()
        (template / "kernel-metadata.json").write_text('{"id":"me/original"}')
        with patch.object(jobs, "TEMPLATE", template):
            jobs._save(dict(engine="check", ref="me/original", version=1, created=""))
            self.api.kernels_status.return_value.status.name = "COMPLETE"
            self.api.kernels_logs.return_value = "latest"
            self.assertEqual(jobs.logs("me/original"), "latest")
            self.api.kernels_status.assert_called_once_with("me/original")
            self.api.kernels_logs.assert_called_once_with("me/original")
            for target in (None, "other/original-ckpt-0123456789abcdef", "me/original-ckpt-../secret"):
                with self.assertRaises(ValueError):
                    jobs.checkpoints("me/original", target)
            target = "me/original-ckpt-0123456789abcdef"
            with patch.object(jobs, "checkpoint_dataset", return_value=SimpleNamespace(versions=[])):
                self.assertEqual(jobs.checkpoints("me/original", target)["dataset"], target)

    def test_quota_duplicate_guard_and_version_pinning(self):
        record = jobs.submit(self.cfg)
        self.assertEqual(self.api.kernels_push.call_args.kwargs["timeout"], str(115 * 60))
        self.assertEqual(record["count"], 1)
        self.assertEqual(jobs.list_jobs()[0]["ref"], record["ref"])
        with self.assertRaises(ValueError):
            jobs.submit(self.cfg)
        self.api.kernels_push.assert_called_once()
        self.api.kernels_status.assert_called_once_with(record["ref"] + "/1")
        with self.assertRaises(ValueError):
            jobs.status("someone/other")
        self.api.kernels_status.return_value.status.name = "COMPLETE"
        self.api.kernels_logs.return_value = json.dumps([{"data": "check\n"}, {"data": "成功"}])
        self.assertEqual(jobs.logs(record["ref"]), "check\n成功")
        self.api.kernels_logs.assert_called_once_with(record["ref"] + "/1")

    def test_checkpoint_roundtrip_and_cancelled_job(self):
        job = jobs.submit(self.cfg)
        self.enterContext(patch.object(jobs, "ROOT", self.base))
        self.enterContext(patch.object(jobs, "OUTPUT", self.base / "output"))
        ref, target = job["ref"], job["checkpoint_ref"]
        self.assertEqual(target, ref + "-ckpt")
        self.assertLessEqual(len(target.split("/")[1]), 50)
        nb = jobs.nbformat.read(jobs.JOBS / ref.split("/")[1] / "train.ipynb", 4)
        self.assertIn(repr(target), nb.cells[1].source)
        self.assertIn("stack.enter_context(checkpoint_monitor(", nb.cells[-1].source)
        client = MagicMock()
        self.api.build_kaggle_client.return_value.__enter__ = Mock(return_value=client)
        self.api.build_kaggle_client.return_value.__exit__ = Mock(return_value=False)
        data = SimpleNamespace(id=18, ref=target, is_private=True, versions=[], current_version_number=0)
        client.datasets.dataset_api_client.get_dataset.return_value = data
        self.api.dataset_status.return_value = "ready"
        versions = {}
        def upload(tmp, **options):
            folder = Path(tmp)
            meta = json.loads((folder / "dataset-metadata.json").read_text())
            self.assertEqual(meta["id"], target)
            self.assertFalse(options["delete_old_versions" if versions else "public"])
            number = len(versions) + 1
            versions[number] = {p.name: p.read_bytes() for p in folder.iterdir() if p.suffix != ".json"}
            self.assertEqual(len(versions[number]), 2)
            data.versions.append(SimpleNamespace(version_number=number, status="Ready"))
            data.current_version_number = number
            return SimpleNamespace(error="", status="ok")
        def listing(key):
            files = versions[int(key.split("/")[-1])]
            return SimpleNamespace(files=[SimpleNamespace(name=n, total_bytes=len(b)) for n, b in files.items()])
        def download(key, name, path, **opts):
            self.assertEqual(key, target + "/1")
            (Path(path) / name).write_bytes(versions[1][name])
        self.api.dataset_create_new.side_effect = self.api.dataset_create_version.side_effect = upload
        self.api.dataset_list_files.side_effect = listing
        self.api.dataset_download_file.side_effect = download
        publish = checkpoint_publisher(target, job["name"])
        for n in (1, 2):
            weight = self.base / f"角色_1-{n:06}.safetensors"
            weight.write_bytes(bytes([n]))
            publish(weight)
        files = jobs.checkpoints(ref)["files"]
        self.assertEqual([f["version"] for f in files], [2, 1])
        self.assertEqual(files[1]["name"], "角色_1-000001.safetensors")
        self.api.kernels_status.return_value.status.name = "CANCEL_ACKNOWLEDGED"
        jobs.status(ref)
        versions[1]["lora-000001.safetensors"] = b"x"
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            jobs.download_checkpoint(ref, 1)
        self.assertFalse(list(jobs.OUTPUT.rglob("*.safetensors")))
        versions[1]["lora-000001.safetensors"] = bytes([1])
        saved = Path(jobs.download_checkpoint(ref, 1)["path"])
        self.assertEqual(saved.read_bytes(), bytes([1]))
        self.assertEqual(saved.name, files[1]["name"])
        data.is_private = False
        with self.assertRaisesRegex(ValueError, "私有"):
            jobs.download_checkpoint(ref, 2)
        with self.assertRaisesRegex(ValueError, "私有"):
            publish(weight)

    def test_running_outputs_use_versioned_session_paths_across_pages(self):
        self.api.kernels_push.return_value.version_number = 3
        ref = jobs.submit(self.cfg)["ref"]
        client = self.api.build_kaggle_client.return_value = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        listing = client.kernels.kernels_api_client.list_kernel_session_output
        def page(req):
            self.assertEqual((req.user_name + "/" + req.kernel_slug, req.version_label), (ref, "v3"))
            names = (["lora/a.toml", "../escape.log", "../steps-rank0.jsonl"] if not req.page_token
                     else ["lora/b.safetensors", "lora/steps-rank1.jsonl", "lora/metrics.jsonl"])
            return SimpleNamespace(files=[SimpleNamespace(file_name=n) for n in names],
                                   next_page_token="" if req.page_token else "more", log="")
        listing.side_effect = page
        self.assertEqual(jobs.outputs(ref), dict(state="RUNNING", has_log=False,
                                                files=["lora/a.toml", "lora/b.safetensors", "lora/metrics.jsonl",
                                                       "lora/steps-rank1.jsonl"]))
        self.assertEqual(listing.call_count, 2)
        self.api.kernels_output.assert_not_called()

    def test_running_download_only_matches_selected_files(self):
        ref = jobs.submit(self.cfg)["ref"]
        self.enterContext(patch.object(jobs, "ROOT", self.base))
        self.enterContext(patch.object(jobs, "OUTPUT", self.base / "output"))
        for bad in [["../a.log"], ["a:b.txt"], ["a.*"], "a.log", [1]]:
            with self.assertRaises(ValueError):
                jobs.download(ref, bad)
        self.api.kernels_output.assert_not_called()
        self.api.kernels_output.return_value = ([], "")
        with self.assertRaisesRegex(ValueError, "尚未提供"):
            jobs.download(ref)
        self.assertEqual(list(jobs.OUTPUT.iterdir()), [])
        weight = "lora/model.1.safetensors"
        def output(version, path, file_pattern, page_size):
            self.assertEqual(version, ref + "/1")
            self.assertIsNotNone(re.search(file_pattern, weight))
            for name in ["other/" + weight, weight + ".log", weight.replace(".", "x", 1)]:
                self.assertIsNone(re.search(file_pattern, name))
            return [str(Path(path) / weight)], ""
        self.api.kernels_output.side_effect = output
        self.assertEqual(jobs.download(ref, [weight])["files"], [weight])

    def test_rejected_submission_can_retry_and_download_safely(self):
        self.api.kernels_push.return_value.error = "Rejected"
        with self.assertRaisesRegex(ValueError, "Rejected"):
            jobs.submit(self.cfg)
        self.assertEqual(jobs.logs(jobs.list_jobs()[0]["ref"]), "Rejected")
        self.api.kernels_push.return_value.error = ""
        ref = jobs.submit(self.cfg)["ref"]
        self.api.kernels_status.return_value.status.name = "COMPLETE"
        def output(version, path, file_pattern, page_size):
            self.assertEqual(version, ref + "/1")
            for unsafe in ("/etc/model.toml", "../test.toml", "a/../model.log", "a:b.safetensors"):
                self.assertIsNone(re.search(file_pattern, unsafe))
            weight = "lora/角色_1-20261220-112233/角色_1.safetensors"
            self.assertIsNotNone(re.search(file_pattern, weight))
            return [str(Path(path) / weight)], ""
        self.api.kernels_output.side_effect = output
        with patch.object(jobs, "ROOT", self.base), patch.object(jobs, "OUTPUT", self.base / "output"):
            self.assertNotEqual(jobs.download(ref)["path"], jobs.download(ref)["path"])
