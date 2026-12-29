from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from cloud.anima_runtime import anima_entry
from cloud import profile_step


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
    Trainer().train(SimpleNamespace(pretrained_model_name_or_path="mount", vae="mounted-vae", output_dir="."))
"""

TRAINER = """\
from contextlib import nullcontext
from unittest.mock import Mock
class Trainer:
    def all_reduce_network(self, accelerator, network):
        pass

    def train(self, args):
        print(args.pretrained_model_name_or_path, args.vae)
        accelerator = Mock(process_index=0, optimizer_step_was_skipped=False)
        accelerator.accumulate.return_value = nullcontext()
        optimizer, network, training_model, loss = Mock(), Mock(), Mock(), Mock()
        loss.detach.return_value.item.return_value = 0.25
        global_step = 3
        for epoch in range(2):
            skipped_dataloader, train_dataloader = None, [{}, {}]
            for step, batch in enumerate(skipped_dataloader or train_dataloader):
                accelerator.sync_gradients = step == 1
                with accelerator.accumulate(training_model):
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        self.all_reduce_network(accelerator, network)  # sync DDP grad manually
                    optimizer.step()
                if accelerator.sync_gradients:
                    global_step += 1
                current_loss = loss.detach().item()
        print("saved", global_step)
"""


class AnimaRuntimeTests(TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory()))
        self.profile = Path(profile_step.__file__).read_text("utf8")
        self.entry = "scripts/dev/anima_train_network.py"
        self.trainer = self.repo / "vendor/sd-scripts/train_network.py"
        for file, source in ((self.repo / self.entry, WRAPPER), (self.trainer, TRAINER)):
            file.parent.mkdir(parents=True)
            file.write_text(source, encoding="utf8")

    def test_only_staged_weights_overridden_and_original_entry_preserved(self):
        with ExitStack() as stack:
            path = anima_entry(stack, self.repo, self.entry, {"MODEL": "temp/model's.safetensors"}, self.profile)
            out = subprocess.check_output([sys.executable, path], cwd=self.repo, text=True)
            self.assertEqual(out.splitlines(), ["temp/model's.safetensors mounted-vae", "saved 5"])
            rows = [json.loads(line) for line in (self.repo / "steps-rank0.jsonl").read_text().splitlines()]
            self.assertEqual([(r["step"], r["microbatches"]) for r in rows], [(4, 2), (5, 2)])
        self.assertFalse(Path(path).exists())
        self.assertEqual(self.trainer.read_text("utf8"), TRAINER)
        self.assertEqual((self.repo / self.entry).read_text("utf8"), WRAPPER)

    def test_unknown_trainer_uses_original_entry(self):
        self.trainer.write_text("class NewTrainer: pass", encoding="utf8")
        with ExitStack() as stack:
            self.assertEqual(anima_entry(stack, self.repo, self.entry, {"MODEL": "temp"}, self.profile), self.entry)
