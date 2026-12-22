"""Exercise the same monitor used in the Notebook, without Torch or a network."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
import zipfile

from cloud.checkpoint_monitor import checkpoint_monitor


def weights():
    header = json.dumps({"layer": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
    data = header.ljust((len(header) + 7) // 8 * 8).encode()
    return len(data).to_bytes(8, "little") + data + bytes(4)


class CheckpointChecks(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def test_incomplete_weight_is_not_published_and_final_weight_is_drained(self):
        first = self.folder / "角色-000001.safetensors"
        last = self.folder / "角色.safetensors"
        received = []
        uploaded = Event()

        def publish(path):
            received.append((path.name, path.read_bytes()))
            uploaded.set()

        with checkpoint_monitor(self.folder, "角色", "safetensors", publish, interval=0.01, timeout=3):
            (self.folder / "角色-state.safetensors").write_bytes(weights())
            (self.folder / "other.safetensors").write_bytes(weights())
            (self.folder / "state").mkdir()
            (self.folder / "state" / last.name).write_bytes(weights())
            first.write_bytes(weights()[:-1])
            self.assertFalse(uploaded.wait(0.1))
            first.write_bytes(weights())
            self.assertTrue(uploaded.wait(3))
            last.write_bytes(weights())
        self.assertEqual(received, [(first.name, weights()), (last.name, weights())])
        self.assertEqual(first.read_bytes(), weights())
        self.assertFalse(list(self.folder.glob(".checkpoints-*")))

    def test_step_checkpoint_and_failed_upload_do_not_hide_training_error(self):
        step = self.folder / "model-step00000001.pt"
        last = self.folder / "model.pt"
        uploaded = Event()
        seen = []

        def publish(path):
            seen.append(path.name)
            if path.name == step.name:
                uploaded.set()
                raise RuntimeError("private transport detail")

        with redirect_stdout(StringIO()) as log, self.assertRaisesRegex(ValueError, "trainer"):
            with checkpoint_monitor(self.folder, "model", "pt", publish, interval=0.01, timeout=3):
                with zipfile.ZipFile(step, "w") as archive:
                    archive.writestr("archive/data.pkl", b"fake")
                self.assertTrue(uploaded.wait(3))
                (self.folder / "model-000001.pt").write_bytes(step.read_bytes()[:-10])
                last.write_bytes(step.read_bytes())
                raise ValueError("trainer")
        self.assertEqual(seen, [step.name, last.name])
        self.assertNotIn("private transport detail", log.getvalue())
