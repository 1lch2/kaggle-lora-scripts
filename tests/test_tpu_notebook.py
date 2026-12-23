import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import nbformat

from tpu.build import build, HERE, NOTEBOOK
from tpu.inputs import check_images, resolve_inputs


class TpuNotebookTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((HERE / "plan.json").read_text(encoding="utf8"))

    def test_reproducible_notebook(self):
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        self.assertEqual(notebook, build())
        self.assertEqual(notebook.metadata.kernelspec.name, "python3")
        self.assertNotIn("kaggle", notebook.metadata)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                self.assertFalse(cell.outputs)
                self.assertIsNone(cell.execution_count)
                compile(cell.source, cell.id, "exec")

    def test_reference_geometry(self):
        s = self.plan["settings"]
        self.assertEqual((s["max_train_epochs"], s["train_batch_size"], s["gradient_accumulation_steps"]), (1, 1, 1))
        self.assertEqual((s["network_dim"], s["network_alpha"], s["optimizer_type"]), (16, 8, "Prodigy"))
        self.assertEqual((s["mixed_precision"], s["save_precision"]), ("bf16", "fp16"))
        self.assertEqual(self.plan["dataset"]["batch_size"], 1)
        self.assertEqual(self.plan["dataset"]["resolution"], 1024)
        self.assertTrue(s["cache_latents"] and s["cache_text_encoder_outputs"] and s["gradient_checkpointing"])

    def test_mount_and_labels(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            for name in ("anima-base-v1.0.safetensors", "qwen_image_vae.safetensors",
                         "qwen_3_06b_base.safetensors", "core-26863d6df9e7.pack"):
                (base / name).touch()
            dataset = base / "datasets" / "owner" / "example" / "照片"
            for group in self.plan["groups"]:
                directory = dataset / group["name"]
                directory.mkdir(parents=True)
                for i in range(group["count"]):
                    (directory / f"{i}.jpg").touch()
                    (directory / f"{i}.txt").touch()
            paths, source = resolve_inputs(root, self.plan, "26863d6df9e7")
            self.assertEqual(source, base)
            self.assertEqual(Path(paths["IMAGE_DIR"]), dataset)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(check_images(paths, self.plan), 84)
                (directory / "1.txt").unlink()
                with self.assertRaisesRegex(ValueError, "标签"):
                    check_images(paths, self.plan)
            (directory / "qwen_image_vae.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "唯一"):
                resolve_inputs(root, self.plan, "26863d6df9e7")
