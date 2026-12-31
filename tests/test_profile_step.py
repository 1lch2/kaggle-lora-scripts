import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from cloud.profile_step import StepTimer


def batch(timer, sync=True):
    timer.begin({"latents": SimpleNamespace(shape=(1, 16, 64, 96))})
    for index in (1, 2, 3, 4, 5) if sync else (1, 2, 4, 5):
        timer.mark(index)


class StepTimerTests(TestCase):
    def test_accumulation_and_resumed_steps(self):
        with TemporaryDirectory() as folder, patch("cloud.profile_step.time.perf_counter", side_effect=range(20)):
            timer = StepTimer(SimpleNamespace(process_index=1), folder)
            batch(timer, sync=False)
            batch(timer)
            timer.end(47, float("nan"), True)
            batch(timer)
            timer.end(48, .2, False)
            first, second = map(json.loads, (Path(folder) / "steps-rank1.jsonl").read_text().splitlines())
        self.assertEqual((first["step"], first["microbatches"], first["seconds"], first["gap_s"]), (47, 2, 11, 1))
        self.assertEqual((first["samples"], second["samples"]), (2, 1))
        self.assertEqual((first["forward_s"], first["reduce_s"], first["optimizer_s"]), (2, 1, 2))
        self.assertTrue(first["skipped"])
        self.assertIsNone(first["loss"])
        self.assertEqual((second["step"], second["microbatches"], second["seconds"], second["gap_s"]), (48, 1, 7, 1))
        self.assertEqual((second["forward_s"], second["loss"], second["latent_w"]), (1, .2, 96))

    def test_write_error_disables_only_profiling(self):
        timer = StepTimer(SimpleNamespace(process_index=0), ".")
        with patch.object(Path, "open", side_effect=OSError("disk full")) as write, patch("builtins.print"):
            for step in (1, 2):
                batch(timer)
                timer.end(step, .1, False)
        write.assert_called_once()
