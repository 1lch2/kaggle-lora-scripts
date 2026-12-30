"""Offline local ZIP selection and staging tests. No uploads or Kaggle credentials."""
import io
import json
from datetime import timedelta
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
from zlib import crc32

from PIL import Image

from cloud.data_layout import zip_entries
from tests.test_zip_decrypt import ENCRYPTED_ZIP
import zip_passwords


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
        vault = {}
        keyring = self.enterContext(patch.object(zip_passwords, "keyring"))
        keyring.get_password.side_effect = lambda service, user: vault.get((service, user))
        keyring.set_password.side_effect = lambda service, user, val: vault.update({(service, user): val})
        keyring.delete_password.side_effect = lambda service, user: vault.pop((service, user))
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

    def test_encrypted_upload_and_private_notebook(self):
        self.enterContext(patch.dict(sys.modules, {"kaggle": SimpleNamespace(api=self.api), "assets": self.assets}))
        import webui
        import jobs
        self.enterContext(patch.object(webui, "assets", self.assets))
        self.enterContext(patch.object(jobs, "JOBS", self.root / "jobs"))
        self.enterContext(patch("tempfile.tempdir", str(self.root)))
        self.api.quota_view.return_value.gpu_quota = SimpleNamespace(
            time_used=None, time_reserved=None, total_time_allowed=timedelta(hours=3))
        self.api.build_kaggle_client.return_value = MagicMock()
        push = self.api.build_kaggle_client.return_value.__enter__.return_value.kernels.kernels_api_client.save_kernel
        push.return_value = SimpleNamespace(error="", version_number=1, invalid_dataset_sources=[],
                                            invalid_kernel_sources=[])
        client = webui.app.test_client()
        def post(route, **data):
            return client.post("/api/" + route, base_url=webui.URL, headers={"Origin": webui.URL}, json=data)

        self.path.write_bytes(ENCRYPTED_ZIP)
        scan = post("scan", path=str(self.path), kind="data").get_json()
        upload = dict(token=scan["token"], paths=[self.path.name], slug="my-data", title="Example", confirm="private")
        failed = post("upload", **upload, zip_password="wrong-example")
        self.assertEqual(failed.status_code, 400)
        self.assertNotIn("wrong-example", failed.get_data(as_text=True))
        self.api.dataset_create_new.assert_not_called()

        def inspect(temp, **kwargs):
            self.assertFalse(kwargs["public"])
            self.assertEqual({p.name for p in Path(temp).iterdir()}, {"dataset-metadata.json", self.path.name})
            self.assertEqual((Path(temp) / self.path.name).read_bytes(), ENCRYPTED_ZIP)
            self.assertNotIn(b"zip-test", (Path(temp) / "dataset-metadata.json").read_bytes())
            return self.api.dataset_create_new.return_value
        self.api.dataset_create_new.side_effect = inspect
        result = post("upload", **upload, zip_password="zip-test").get_json()
        self.assertEqual(result["ref"], "me/my-data")
        target = dict(ref=result["ref"], path=self.path.name)
        self.assertEqual(post("zip-password", **target).get_json(), {"saved": True})
        self.assertFalse(zip_passwords.lookup("other", target["ref"], self.path.name))
        self.assertFalse(zip_passwords.lookup("me", target["ref"], "another.zip"))
        self.assertFalse(zip_passwords.lookup("me", "me/other", self.path.name))

        mount = self.root / "datasets" / target["ref"]
        mount.mkdir(parents=True)
        (mount / self.path.name).write_bytes(ENCRYPTED_ZIP)
        (mount / "model.safetensors").touch()
        self.enterContext(patch.object(self.assets, "source_files",
                                        return_value=[dict(path=p.name) for p in mount.iterdir()]))
        cfg = dict(engine="sdxl", data_ref=target["ref"], data_zip=True, train_data_dir=self.path.name,
                   model_ref=target["ref"], pretrained_model_name_or_path="model.safetensors")
        preview = post("preview", cfg=cfg).get_json()
        self.assertTrue(preview["zip_password_saved"])
        self.assertNotIn("zip-test", json.dumps([preview, result]))
        self.assertEqual(post("submit", cfg=cfg, confirm="T4").status_code, 400)
        push.assert_not_called()
        job = post("submit", cfg=cfg, confirm="T4", use_zip_password=True).get_json()
        self.assertEqual(job.get("state"), "QUEUED", job.get("error"))
        self.api.kernels_push.assert_not_called()
        req = push.call_args.args[0]
        self.assertTrue(req.is_private and req.enable_gpu and req.enable_internet)
        self.assertEqual((req.slug, req.dataset_data_sources, req.session_timeout_seconds, req.machine_shape),
                         (job["ref"], [target["ref"]], 7200, "NvidiaTeslaT4"))
        for path in jobs.JOBS.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"zip-test", path.read_bytes())
        scope = {}
        cells = json.loads(req.text)["cells"]
        for cell in cells:
            if cell["cell_type"] == "code":
                exec(cell["source"].replace('"/kaggle/input"', repr(str(self.root))), scope)
            if cell["id"] == "inspect":
                break
        extracted = Path(scope["PATHS"]["IMAGE_DIR"])
        self.assertEqual((extracted / "2_low/img.txt").read_text(), "blue")
        scope["GPU"] = None
        with self.assertRaisesRegex(RuntimeError, "未检测到 CUDA"):
            exec(next(cell["source"] for cell in cells if cell["id"] == "train"), scope)
        self.assertFalse(extracted.exists())
        self.assertEqual(post("zip-password", **target, password="").get_json(), {"saved": False})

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
