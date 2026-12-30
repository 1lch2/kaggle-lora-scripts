"""Exercise the generated Notebook with local fixture files, without CUDA or Kaggle."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import sys
import tomllib
import zipfile

import jobs
import training


class MossNotebookChecks(TestCase):
    def test_mounted_zip_to_native_configs(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        models = root / "datasets/me/weights"
        models.mkdir(parents=True)
        for filename in training.MOSS_FILES.values():
            (models / filename).touch()
        archive = root / "photos" / "images.zip"
        archive.parent.mkdir()
        with zipfile.ZipFile(archive, "w") as out:
            for group in ("1_low", "3_high"):
                out.writestr(f"wrapped/{group}/example.png", group)
                out.writestr(f"wrapped/{group}/example.txt", "caption")
        cfg = jobs.normalize(dict(engine="moss", data_ref="me/photos", data_zip=True,
            train_data_dir="images.zip", model_ref="me/weights", **training.MOSS_FILES,
            resolution=768, lr_scheduler="cosine", network_dim=4, network_alpha=2, learning_rate=0.0002,
            advanced=dict(max_train_steps=8, lr_warmup_steps=2, gradient_accumulation_steps=2,
                          weight_decay=0.02, max_grad_norm=0.75, timestep_sampling="uniform", loss_type="huber",
                          save_every_n_steps=4, keep_last=1, flip_aug=True, caption_dropout_rate=0,
                          shuffle_caption=True, keep_tokens=1, caption_tag_dropout_rate=0.1, caption_variants=3)))
        notebook, meta = jobs._generate(cfg, "me/test-moss")
        self.assertEqual(meta["dataset_sources"], ["me/photos", "me/weights"])
        self.assertTrue(meta["is_private"] and meta["enable_internet"])
        cells = {cell.id: cell.source for cell in notebook.cells}
        repo = root / "trainer"
        (repo / "configs").mkdir(parents=True)
        scope = dict(BASE=root, REPO=repo, staged_weights={})
        exec(cells["parameters"].replace('"/kaggle/input"', repr(str(root))), scope)
        with patch("tempfile.tempdir", str(root)):
            exec(cells["inspect"].replace('"/kaggle/working"', repr(str(root))), scope)
        self.addCleanup(scope["cleanup_training_zip"])
        # Hard links do not need Windows' optional symbolic-link privilege.
        with patch.object(Path, "symlink_to", Path.hardlink_to):
            exec(cells["preflight"], scope)
        configs = repo / "configs/user"
        train = {}
        with patch.dict(sys.modules, kohakuengine=SimpleNamespace(use_config=lambda _: None)):
            exec((configs / "studio.py").read_text(encoding="utf8"), train)
        self.assertEqual((train["STEPS"], train["DIM"], train["ALPHA"], train["LR"]), (8, 4, 2, 0.0002))
        self.assertEqual(train["TARGET_AREA"], 768 ** 2)
        self.assertEqual(train["SCHEDULE"], dict(mode="cosine", warmup=2, end=-1))
        self.assertEqual((train["GRAD_ACC"], train["GRAD_CLIP"], train["WEIGHT_DECAY"]), (2, 0.75, 0.02))
        self.assertEqual((train["TIMESTEP"], train["TIMESTEP_KWARGS"], train["LOSS"]), ("uniform", {}, "huber"))
        self.assertEqual((train["SAVE_EVERY"], train["KEEP_LAST"], train["SAVE_FORMAT"]), (4, 1, "comfy"))
        self.assertTrue(train["CHECKPOINT_EXPORT"])
        self.assertFalse(train["FINAL_CHECKPOINT"])
        self.assertEqual(train["CAPTION"], dict(template="tags", shuffle=True, keep_first=1, tag_dropout=0.1))
        self.assertEqual((train["TEXT_DROP"], train["CAPTION_VARIANTS"], train["FLIP"]), (0, 3, True))
        data = Path(train["DATASETS"][0]["path"])
        self.assertEqual({p.name for p in data.iterdir()}, {"1_group0", "3_group1"})
        for prefix, name in (("1_group0", "1_low"), ("3_group1", "3_high")):
            self.assertEqual((data / prefix / "example.png").read_text(), name)
            self.assertEqual((data / prefix / "example.txt").read_text(), "caption")
        self.assertEqual(len(list(Path(train["WEIGHTS"]).glob("*/*.safetensors"))), 3)
        result = scope["MOSS_RUN"]
        parsed = tomllib.loads((result / "train.toml").read_text(encoding="utf8"))
        self.assertEqual(parsed["max_train_steps"], train["STEPS"])

        # Child process logs can arrive before the metrics writer finishes its row.
        events, calls = [], []
        def run(args, on_line=None):
            calls.append(args)
            if on_line:
                metrics = result / "metrics.jsonl"
                metrics.write_text('{"step":1,"loss":0.', encoding="utf8")
                on_line()
                with metrics.open("a", encoding="utf8") as out:
                    out.write('3}\n')
                on_line()
                on_line()
        scope.update(run=run, PYTHON="python", RUN_TRAINING=False)

        def capture(*args, **kwargs):
            if args[0].startswith("LORA_TB "):
                events.append(json.loads(args[0].removeprefix("LORA_TB ")))
        scope["print"] = capture
        exec(cells["train"], scope)
        scope["train_moss"]()
        self.assertEqual([args[2] for args in calls[:3]],
                         ["scripts/data/cache_text.py", "scripts/data/cache_latents.py", "scripts/train/moss.py"])
        self.assertEqual(events, [{"step": 1, "values": {"loss": 0.3}}])
