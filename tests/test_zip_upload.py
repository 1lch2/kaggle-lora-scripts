"""Offline local ZIP selection and staging tests. No uploads or Kaggle credentials."""
import io
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image


class ZipUploadTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.api = Mock()
        self.api.get_config_value.return_value = "me"
        self.api.dataset_create_new.return_value = SimpleNamespace(status="ready", error="", url="")
        with patch.dict(sys.modules, {"kaggle": SimpleNamespace(api=self.api)}):
            import assets
        self.assets = assets
        self.enterContext(patch.object(assets, "api", self.api))
        self.enterContext(patch.object(assets, "_scans", {}))
        buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(buf, "PNG")
        self.image = buf.getvalue()
        self.path = self.root / "data.zip"
        with ZipFile(self.path, "w") as archive:
            for group in ("1_low", "2_medium", "3_high"):
                archive.writestr(f"样本/{group}/1.png", self.image)
                archive.writestr(f"样本/{group}/1.TXT", group)
            archive.writestr("样本/1_low/no-caption.png", self.image)
            archive.writestr("样本/extra.txt", "not selected")
            archive.writestr("样本/notes.pdf", "not selected")

    def test_upload_selected_pairs_only(self):
        scan = self.assets.scan_local(str(self.path), "data")
        self.assertEqual(scan["count"], 3)
        self.assertTrue(scan["archive"])
        self.assertEqual(len(scan["warnings"]), 1)
        selected = ["样本/1_low/1.png", "样本/3_high/1.png"]
        self.assertEqual(scan["files"][0]["caption"], "1_low")
        self.assertEqual(self.assets.preview(scan["token"], selected[0])[1], "image/jpeg")
        self.assertFalse((self.root / "样本").exists())

        def inspect(temp, **kwargs):
            self.assertFalse(kwargs["public"])
            self.assertEqual({p.name for p in Path(temp).iterdir()}, {"dataset-metadata.json", "training.zip"})
            with ZipFile(Path(temp) / "training.zip") as out:
                self.assertEqual(set(out.namelist()), set(selected + ["样本/1_low/1.txt", "样本/3_high/1.txt"]))
                self.assertEqual(out.read("样本/3_high/1.txt"), b"3_high")
                self.assertEqual(out.read(selected[0]), self.image)
            return self.api.dataset_create_new.return_value

        self.api.dataset_create_new.side_effect = inspect
        self.assets.upload(scan["token"], "my-data", "Example", selected)
        self.api.dataset_create_new.assert_called_once()

    def test_changed_or_unsafe_archive_is_rejected(self):
        token = self.assets.scan_local(str(self.path), "data")["token"]
        with ZipFile(self.path, "a") as archive:
            archive.writestr("../outside.png", self.image)
        with self.assertRaises(ValueError):
            self.assets.upload(token, "my-data", "Example")
        with self.assertRaises(ValueError):
            self.assets.scan_local(str(self.path), "data")
        self.api.dataset_create_new.assert_not_called()

    def test_flat_folders_and_models(self):
        for group in ("a", "b"):
            path = self.root / group
            path.mkdir()
            (path / "1.png").write_bytes(self.image)
            (path / "1.txt").write_text(group, encoding="utf8")
        scan = self.assets.scan_local(str(self.root), "data")
        self.assertFalse(scan["archive"])
        self.assertEqual([f["name"] for f in scan["files"]], ["1.png", "1_2.png"])
        self.assertEqual(self.assets.preview(scan["token"], "a/1.png")[1], "image/jpeg")
        model = self.root / "model.safetensors"
        model.write_bytes(b"mock")
        self.assertEqual(self.assets.scan_local(str(model), "model")["count"], 1)
