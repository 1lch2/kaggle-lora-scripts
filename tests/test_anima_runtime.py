from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from cloud.anima_runtime import anima_entry, keep_anima_tail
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
        unet = Mock(blocks=[Mock() for _ in range(4)])
        if unet:
            if unet.blocks:
                unet.enable_gradient_checkpointing()
        print([block.disable_gradient_checkpointing.call_count for block in unet.blocks])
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
            path = anima_entry(stack, self.repo, self.entry, {"MODEL": "temp/model's.safetensors"}, self.profile,
                               keep_tail=True)
            out = subprocess.check_output([sys.executable, path], cwd=self.repo, text=True)
            self.assertEqual(out.splitlines(), ["temp/model's.safetensors mounted-vae", "[0, 0, 1, 1]", "saved 5"])
            rows = [json.loads(line) for line in (self.repo / "steps-rank0.jsonl").read_text().splitlines()]
            self.assertEqual([(r["step"], r["microbatches"]) for r in rows], [(4, 2), (5, 2)])
        self.assertFalse(Path(path).exists())
        self.assertEqual(self.trainer.read_text("utf8"), TRAINER)
        self.assertEqual((self.repo / self.entry).read_text("utf8"), WRAPPER)

    def test_unknown_trainer_uses_original_entry(self):
        self.trainer.write_text("class NewTrainer: pass", encoding="utf8")
        with ExitStack() as stack:
            self.assertEqual(anima_entry(stack, self.repo, self.entry, {"MODEL": "temp"}, self.profile,
                                         keep_tail=False), self.entry)

    def test_modal_only_keeps_the_requested_trailing_blocks(self):
        self.trainer.write_text(TRAINER.replace("range(4)", "range(28)"), encoding="utf8")
        with ExitStack() as stack:
            path = anima_entry(stack, self.repo, self.entry, {}, self.profile, modal_tail_blocks=14)
            out = subprocess.check_output([sys.executable, path], cwd=self.repo, text=True)
            self.assertEqual(json.loads(out.splitlines()[1]), [0] * 14 + [1] * 14)

    def test_preserve_full_checkpointing_outside_small_cached_t4_runs(self):
        settings = dict(gradient_checkpointing=True, train_batch_size=1, cache_latents=True,
                        cache_text_encoder_outputs=True)
        plan = dict(settings=settings, dataset={"resolution": [768, 1024]})
        self.assertTrue(keep_anima_tail("Tesla T4", plan))
        self.assertFalse(keep_anima_tail("Tesla P100", plan))
        self.assertFalse(keep_anima_tail("T4", plan | {"dataset": {"resolution": 1536}}))
        for changes in (dict(gradient_checkpointing=False), dict(cpu_offload_checkpointing=True),
                        dict(unsloth_offload_checkpointing=True), dict(blocks_to_swap=6),
                        dict(train_batch_size=2), dict(cache_latents=False), dict(cache_text_encoder_outputs=False)):
            self.assertFalse(keep_anima_tail("T4", plan | {"settings": settings | changes}))
        with ExitStack() as stack:
            path = anima_entry(stack, self.repo, self.entry, {}, self.profile, keep_tail=False)
            out = subprocess.check_output([sys.executable, path], cwd=self.repo, text=True)
            self.assertEqual(out.splitlines(), ["mount mounted-vae", "[0, 0, 0, 0]", "saved 5"])
