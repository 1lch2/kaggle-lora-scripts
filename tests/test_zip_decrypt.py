"""Exercise the Notebook's input cell offline, including cleanup on failure."""
from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile, ZipInfo

from cloud.data_layout import check_zip_encryption


# bsdtar --format zip --options zip:encryption=zipcrypt --passphrase zip-test
# -cf fixture.zip 2_low/img.png 2_low/img.txt other.txt (1x1 blue PNG + test captions)
ENCRYPTED_ZIP = b64decode(
    "UEsDBBQACQAIAEAEn10AAAAAAAAAAAAAAAANACAAMl9sb3cvaW1nLnBuZ3V4CwABBAAAAAAEAAAAAFVUDQAHeDI1a3gyNWt4"
    "MjVrlKwqbaRQEOWpoofBL+rS2IHei2LK4ZKdki8+z9YvA+CZr5UuckY9Vjh7UL9OtjCTs+qtGPBRkvackFbnDbCf4UU9ANRN"
    "58hyo4bHHFBLBwhX0y8xTAAAAEUAAABQSwMEFAAJAAgAQASfXQAAAAAAAAAAAAAAAA0AIAAyX2xvdy9pbWcudHh0dXgLAAEE"
    "AAAAAAQAAAAAVVQNAAd4MjVreDI1a3gyNWur4FswaNXBvSYHvxg2GirK0r1QSwcItMo2nhIAAAAEAAAAUEsDBBQACQAIAEAE"
    "n10AAAAAAAAAAAAAAAAJACAAb3RoZXIudHh0dXgLAAEEAAAAAAQAAAAAVVQNAAd4MjVreDI1a3gyNWs+1d3Xd8218hJZWmn6"
    "VIRvTxlQSwcIfVV2+BIAAAAEAAAAUEsBAhQDFAAJAAgAQASfXVfTLzFMAAAARQAAAA0AGAAAAAAAAAAAALaBAAAAADJfbG93"
    "L2ltZy5wbmd1eAsAAQQAAAAABAAAAABVVAUAAXgyNWtQSwECFAMUAAkACABABJ9dtMo2nhIAAAAEAAAADQAYAAAAAAAAAAAA"
    "toGnAAAAMl9sb3cvaW1nLnR4dHV4CwABBAAAAAAEAAAAAFVUBQABeDI1a1BLAQIUAxQACQAIAEAEn119VXb4EgAAAAQAAAAJ"
    "ABgAAAAAAAAAAAC2gRQBAABvdGhlci50eHR1eAsAAQQAAAAABAAAAABVVAUAAXgyNWtQSwUGAAAAAAMAAwD1AAAAfQEAAAAA"
)


class TrainingZipTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("tempfile.tempdir", str(self.root)))
        self.path = self.root / "training.zip"
        self.path.write_bytes(ENCRYPTED_ZIP)
        cloud = Path(__file__).resolve().parents[1] / "cloud"
        self.cell = "\n".join((cloud / name).read_text(encoding="utf8")
                              for name in ("data_layout.py", "inspect_inputs.py"))
        self.scope = dict(Path=Path, IMAGE_DIR=str(self.path), PATHS={"IMAGE_DIR": str(self.path)},
                          PLAN=dict(archive=True, subset=dict(caption_extension=".txt"), json_labels=False),
                          NUM_GPUS=1, BATCH_SIZE=1, SETTINGS={}, REPEATS=1)

    def test_decrypt_selected_files_and_cleanup(self):
        getter = self.scope["get_zip_password"] = Mock(return_value="zip-test")
        exec(self.cell, self.scope)
        self.scope["check_inputs"]()
        getter.assert_called_once_with()
        extracted = Path(self.scope["PATHS"]["IMAGE_DIR"])
        self.assertEqual(self.scope["PLAN"]["groups"], [dict(name="2_low", count=1, repeats=2)])
        self.assertEqual((extracted / "2_low/img.txt").read_bytes(), b"blue")
        self.assertFalse((extracted / "other.txt").exists())
        self.scope["cleanup_training_zip"]()
        self.assertFalse(extracted.exists())
        self.assertEqual(self.scope["PATHS"]["IMAGE_DIR"], str(self.path))

    def test_missing_or_wrong_password(self):
        with self.assertRaisesRegex(ValueError, "已加密"):
            exec(self.cell, self.scope)
        self.scope["get_zip_password"] = Mock(return_value="invalid-secret")
        with self.assertRaisesRegex(ValueError, "密码错误") as exc:
            exec(self.cell, self.scope)
        self.assertNotIn("invalid-secret", str(exc.exception))
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_plain_zip_skips_password(self):
        with ZipFile(self.path, "w") as archive:
            archive.writestr("1.png", b"sample")
            archive.writestr("1.txt", b"caption")
        getter = self.scope["get_zip_password"] = Mock()
        exec(self.cell, self.scope)
        getter.assert_not_called()
        self.scope["cleanup_training_zip"]()

    def test_unsupported_encryption(self):
        for method, flags in [(99, 1), (8, 0x41)]:
            info = ZipInfo("img.png")
            info.compress_type, info.flag_bits = method, flags
            with self.assertRaisesRegex(ValueError, "AES"):
                check_zip_encryption(info)
