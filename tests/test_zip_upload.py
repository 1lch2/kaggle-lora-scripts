"""Offline local ZIP selection and staging tests. No uploads or Kaggle credentials."""
import io
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
from zlib import crc32

from PIL import Image

from cloud.data_layout import zip_entries


def unicode_entry(original, name):
    info = ZipInfo(original)
    encoded = name.encode("utf-8")
    # Info-ZIP Unicode Path (version 1) with the CRC of the original filename.
    info.extra = struct.pack("<HHBI", 0x7075, 5 + len(encoded), 1, crc32(original.encode("ascii"))) + encoded
    return info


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
        self.path = self.root / "训练样本.zip"
        with ZipFile(self.path, "w") as archive:
            for group in ("1_low", "2_medium", "3_high"):
                archive.writestr(f"样本/{group}/1.png", self.image)
                archive.writestr(f"样本/{group}/1.TXT", group)
            archive.writestr("样本/1_low/no-caption.png", self.image)
            archive.writestr("样本/extra.txt", "not selected")
            archive.writestr("样本/notes.pdf", "not selected")

    def test_upload_original_zip_without_reading_members(self):
        self.enterContext(patch.object(ZipFile, "__init__", side_effect=AssertionError("ZIP opened locally")))
        scan = self.assets.scan_local(str(self.path), "data")
        self.assertEqual(scan["count"], 1)
        self.assertTrue(scan["archive"])
        self.assertEqual(scan["bytes"], self.path.stat().st_size)
        self.assertEqual(scan["files"], [dict(path=self.path.name, name=self.path.name, bytes=scan["bytes"])])
        with self.assertRaises(ValueError):
            self.assets.preview(scan["token"], self.path.name)
        with self.assertRaises(ValueError):
            self.assets.upload(scan["token"], "my-data", "Example", ["样本/1_low/1.png"])

        def inspect(temp, **kwargs):
            self.assertFalse(kwargs["public"])
            self.assertEqual({p.name for p in Path(temp).iterdir()}, {"dataset-metadata.json", self.path.name})
            self.assertEqual((Path(temp) / self.path.name).read_bytes(), self.path.read_bytes())
            return self.api.dataset_create_new.return_value

        self.api.dataset_create_new.side_effect = inspect
        self.assets.upload(scan["token"], "my-data", "Example", [self.path.name])
        self.api.dataset_create_new.assert_called_once()

    def test_encrypted_members_are_rejected(self):
        with ZipFile(self.path) as archive:
            for method, flags in ((8, 1), (8, 0x40), (99, 0)):
                archive.filelist[0].compress_type = method
                archive.filelist[0].flag_bits = flags
                with self.assertRaisesRegex(ValueError, "普通 ZIP"):
                    zip_entries(archive)

    def test_notebook_cleans_partial_extraction(self):
        with ZipFile(self.path, "w") as archive:
            archive.writestr("2_low/1.png", self.image)
            archive.writestr("2_low/1.txt", "caption")
        cloud = Path(__file__).resolve().parents[1] / "cloud"
        cell = "\n".join((cloud / name).read_text("utf8") for name in ("data_layout.py", "inspect_inputs.py"))
        scope = dict(Path=Path, IMAGE_DIR=str(self.path), PATHS={"IMAGE_DIR": str(self.path)},
                     PLAN=dict(archive=True, subset=dict(caption_extension=".txt"), json_labels=False),
                     NUM_GPUS=1, BATCH_SIZE=1, SETTINGS={}, REPEATS=1)
        with patch("tempfile.tempdir", str(self.root)), patch("shutil.copyfileobj", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                exec(cell, scope)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_unicode_path_extra_field(self):
        with ZipFile(self.path, "w") as archive:
            for suffix, data in (("", b""), ("1.png", self.image), ("1.txt", "caption")):
                archive.writestr(unicode_entry("legacy/" + suffix, "样本/" + suffix), data)
        with ZipFile(self.path) as archive:
            files = zip_entries(archive)
            self.assertEqual(set(files), {"样本/1.png", "样本/1.txt"})
            self.assertEqual(archive.read(files["样本/1.txt"]), b"caption")

    def test_unicode_path_cannot_hide_unsafe_or_duplicate_names(self):
        for original, name in (("../1.png", "样本/1.png"), ("1.png", "../1.png"), ("1.png", "样本/2.png")):
            with self.subTest(original=original, name=name):
                with ZipFile(self.path, "w") as archive:
                    archive.writestr("样本/2.png", self.image)
                    archive.writestr(unicode_entry(original, name), self.image)
                with ZipFile(self.path) as archive, self.assertRaisesRegex(ValueError, "ZIP 路径无效|ZIP 包含重名文件"):
                    zip_entries(archive)

    def test_changed_or_unsafe_archive_is_rejected(self):
        token = self.assets.scan_local(str(self.path), "data")["token"]
        with ZipFile(self.path, "a") as archive:
            archive.writestr("../outside.png", self.image)
        with self.assertRaises(ValueError):
            self.assets.upload(token, "my-data", "Example")
        with ZipFile(self.path) as archive, self.assertRaisesRegex(ValueError, "ZIP 路径无效"):
            zip_entries(archive)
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
