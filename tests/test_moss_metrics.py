"""Exercise MOSS metrics in the Notebook process without starting a GPU job."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import jobs


CELL = "\n".join((jobs.ROOT / "cloud" / name).read_text(encoding="utf8")
                 for name in ("gpu_monitor.py", "moss_train.py"))


class MossMetricChecks(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch("subprocess.check_output", return_value=""))
        self.stage = Mock()
        self.scope = dict(MOSS_RUN=self.root, PLAN={"logs": "logs"}, SETTINGS={"max_train_steps": 2},
                          OUTPUT_NAME="example", RUN_TRAINING=True, NUM_GPUS=1, ENV={}, PYTHON="python",
                          weight_stage=self.stage, run=self.run_stage)

    def run_stage(self, args, on_line=None):
        if on_line:
            with (self.root / "metrics.jsonl").open("w", encoding="utf8") as file:
                file.write('{"step":1,"time":101,"loss":0.5,"vram_peak_alloc":11.5}\n')
                file.flush()
                on_line()
                on_line()
                # A row flushed after the last console message must still reach both outputs.
                file.write('{"step":2,"time":102,"loss":0.25,"grad_norm":NaN,"vram_peak_alloc":12}\n')

    def rows(self):
        return [json.loads(line[8:]) for line in self.output.getvalue().splitlines() if line.startswith("LORA_TB ")]

    def test_missing_tensorboard_does_not_hide_metrics_or_trainer_failure(self):
        def fail(args, on_line=None):
            self.run_stage(args, on_line)
            if on_line:
                raise RuntimeError("trainer failed")

        self.scope["run"] = fail
        with patch.dict(sys.modules, {"tensorboard.compat.proto.event_pb2": None}):
            with self.assertRaisesRegex(RuntimeError, "trainer failed"):
                exec(CELL, self.scope)
        self.assertEqual(self.output.getvalue().count("TensorBoard 事件写入失败"), 1)
        self.assertEqual(self.rows(), [
            {"step": 1, "values": {"loss": 0.5, "vram_peak_alloc": 11.5}},
            {"step": 2, "values": {"loss": 0.25, "vram_peak_alloc": 12}},
        ])
        self.stage.close.assert_called_once()
        self.assertIsNone(self.scope["weight_stage"])

    @skipUnless(find_spec("tensorboard"), "本机没有 TensorBoard，跳过真实事件测试")
    def test_downloadable_events_match_studio(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        exec(CELL, self.scope)
        path, = (self.root / "logs").glob("events.out.tfevents.*")
        self.assertRegex(path.relative_to(self.root).as_posix(), jobs.OUTPUT_PATTERN)
        reader = EventAccumulator(str(path)).Reload()
        self.assertEqual(set(reader.Tags()["scalars"]), {"loss", "vram_peak_alloc"})
        for tag in reader.Tags()["scalars"]:
            self.assertEqual([(p.step, p.wall_time, p.value) for p in reader.Scalars(tag)],
                             [(r["step"], 100 + r["step"], r["values"][tag]) for r in self.rows()])
