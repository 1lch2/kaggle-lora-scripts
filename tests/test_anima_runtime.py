from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from cloud.anima_runtime import anima_entry


WRAPPER = """\
import sys
from pathlib import Path
def prefer_upstream_imports(path):
    sys.path.insert(0, str(path))

if __name__ == "__main__":
    upstream_path = Path(__file__).resolve().parents[2] / "vendor/sd-scripts"
    prefer_upstream_imports(upstream_path)
    from train_network import Trainer
    from types import SimpleNamespace
    Trainer().train(SimpleNamespace(pretrained_model_name_or_path="mount", vae="mounted-vae"))
"""

TRAINER = """\
class Trainer:
    def train(self, args):
        print(args.pretrained_model_name_or_path, args.vae)
"""


class AnimaRuntimeTests(TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory()))
        self.entry = "scripts/dev/anima_train_network.py"
        self.trainer = self.repo / "vendor/sd-scripts/train_network.py"
        for file, source in ((self.repo / self.entry, WRAPPER), (self.trainer, TRAINER)):
            file.parent.mkdir(parents=True)
            file.write_text(source, encoding="utf8")

    def test_only_staged_weights_overridden_and_original_entry_preserved(self):
        with ExitStack() as stack:
            path = anima_entry(stack, self.repo, self.entry, {"MODEL": "temp/model's.safetensors"})
            out = subprocess.check_output([sys.executable, path], cwd=self.repo, text=True)
            self.assertEqual(out.strip(), "temp/model's.safetensors mounted-vae")
        self.assertFalse(Path(path).exists())
        self.assertEqual(self.trainer.read_text("utf8"), TRAINER)
        self.assertEqual((self.repo / self.entry).read_text("utf8"), WRAPPER)

    def test_unknown_trainer_uses_original_entry(self):
        self.trainer.write_text("class NewTrainer: pass", encoding="utf8")
        with ExitStack() as stack:
            self.assertEqual(anima_entry(stack, self.repo, self.entry, {"MODEL": "temp"}), self.entry)
