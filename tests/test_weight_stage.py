from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cloud import weight_stage


class WeightStageTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        usage = patch.object(weight_stage.shutil, "disk_usage")
        self.disk = usage.start().return_value
        self.disk.free = 100 << 30
        self.addCleanup(usage.stop)

    def test_same_filename_different_sources_and_directory_encoder(self):
        paths = {"QWEN3": str(self.root)}
        for key in ("MODEL", "VAE"):
            src = self.root / key / "model.safetensors"
            src.parent.mkdir()
            src.write_bytes(key.encode())
            paths[key] = str(src)
        stage = weight_stage.start_weight_stage(paths)
        try:
            copies = stage.result()
            self.assertEqual(set(copies), {"MODEL", "VAE"})
            for key, name in copies.items():
                self.assertEqual(Path(name).read_bytes(), key.encode())
        finally:
            stage.close()
        for key, name in copies.items():
            self.assertFalse(Path(name).exists())
            self.assertEqual(Path(paths[key]).read_bytes(), key.encode())

    def test_no_copy_for_shard_or_insufficient_space(self):
        src = self.root / "model-00001-of-00002.safetensors"
        with patch.object(weight_stage.shutil, "copyfileobj") as copy:
            for name, free in [(src, 100 << 30), (self.root / "model.safetensors", 1)]:
                name.touch()
                self.disk.free = free
                stage = weight_stage.start_weight_stage({"MODEL": str(name)})
                self.addCleanup(stage.close)
                self.assertEqual(stage.result(), {})
            copy.assert_not_called()

    def test_truncated_copy_never_replaces_mount(self):
        src = self.root / "model.safetensors"
        src.write_bytes(b"weight")
        with patch.object(weight_stage.shutil, "copyfileobj", return_value=None):
            stage = weight_stage.start_weight_stage({"MODEL": str(src)})
            self.addCleanup(stage.close)
            self.assertEqual(stage.result(), {})
