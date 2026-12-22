"""Run the Notebook cell locally. The integration check uses an existing TensorBoard."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest import TestCase, skipUnless
from unittest.mock import patch


CELL = (Path(__file__).resolve().parents[1] / "cloud/tensorboard_monitor.py").read_text(encoding="utf8")


class MonitorChecks(TestCase):
    def test_no_training_or_different_logger(self):
        for running, logger in [(False, "tensorboard"), (True, "wandb"), (True, None)]:
            ns = dict(RUN_TRAINING=running, PLAN={"settings": {"log_with": logger}})
            with patch("subprocess.Popen") as popen:
                exec(CELL, ns)
                self.assertIsNone(ns["TB_FOLDER"])
                ns["stop_tensorboard"]()
                popen.assert_not_called()

    def namespace(self, work):
        return dict(PYTHON=Path(sys.executable), WORK=work, REPO=work, ENV=os.environ.copy(),
                    PLAN={"settings": {"log_with": "tensorboard"}, "output": "lora", "logs": "logs"},
                    OUTPUT_NAME="example", RUN_TRAINING=True)

    def test_start_failure_and_repeated_cells(self):
        with TemporaryDirectory() as tmp, patch("subprocess.Popen", side_effect=OSError), redirect_stdout(StringIO()):
            ns = self.namespace(Path(tmp))
            exec(CELL, ns)
            first = ns["TB_FOLDER"]
            exec(CELL, ns)
            self.assertNotEqual(first, ns["TB_FOLDER"])
            self.assertTrue((first / "logs").is_dir())
            self.assertIsNone(ns["_tb_process"])

    @skipUnless(find_spec("tensorboard"), "本机没有 TensorBoard，跳过真实事件测试")
    def test_scalar_stream_and_final_drain(self):
        from tensorboard.compat.proto import event_pb2, summary_pb2
        from tensorboard.summary.writer.record_writer import RecordWriter

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as output:
            ns = self.namespace(Path(tmp))
            exec(CELL, ns)
            worker = ns["_tb_process"]
            try:
                path = ns["TB_FOLDER"] / "logs" / "run" / "events.out.tfevents.test"
                path.parent.mkdir()
                with path.open("wb") as stream:
                    writer = RecordWriter(stream)

                    def write(step, tag, scalar):
                        item = summary_pb2.Summary.Value(tag=tag, simple_value=scalar)
                        event = event_pb2.Event(step=step, summary=summary_pb2.Summary(value=[item]))
                        writer.write(event.SerializeToString())

                    write(12, "loss/current", 0.5)
                    write(12, "lr/unet", 0.125)
                    write(12, "invalid", float("nan"))
                    stream.flush()
                    deadline = time.monotonic() + 15
                    while "LORA_TB " not in output.getvalue() and worker.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.1)
                    self.assertIn("LORA_TB ", output.getvalue())
                    write(13, "loss/current", 0.25)
            finally:
                ns["stop_tensorboard"]()
            self.assertEqual(worker.returncode, 0)
            self.assertIn("TensorBoard loopback http://127.0.0.1:", output.getvalue())
            rows = [json.loads(line[8:]) for line in output.getvalue().splitlines() if line.startswith("LORA_TB ")]
            self.assertEqual(rows, [{"step": 12, "values": {"loss/current": 0.5, "lr/unet": 0.125}},
                                    {"step": 13, "values": {"loss/current": 0.25}}])
