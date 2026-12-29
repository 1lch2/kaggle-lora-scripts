import json
import threading
from unittest import TestCase
from unittest.mock import Mock, patch

from cloud import gpu_monitor as gpu


class GpuMonitorTests(TestCase):
    def test_elapsed_seconds_and_visible_order_with_unsupported_metrics(self):
        output = ("0, GPU-ab, 128, 15109, 0, N/A, 39, 405, [Not Supported]\n"
                  "1, GPU-cd, 3072, 15109, 96, 54.5, 62, 1300, 20\n")
        stop = Mock()
        stop.is_set.side_effect = [False, False, False, False, True]
        with patch.object(gpu.subprocess, "check_output", return_value=output), \
                patch.object(gpu.time, "monotonic", side_effect=[0, 0, .2, 5, 5.3]), \
                patch("builtins.print") as emit:
            gpu._sample_gpus(stop, ["GPU-cd", "0"])
        self.assertAlmostEqual(stop.wait.call_args_list[0].args[0], 4.8)
        samples = [json.loads(call.args[0].removeprefix("LORA_GPU ")) for call in emit.call_args_list]
        self.assertEqual([s["step"] for s in samples], [0, 5])
        values = samples[0]["values"]
        self.assertEqual(values["0/power"], 54.5)
        self.assertEqual(values["1/utilization"], 0)
        self.assertNotIn("1/power", values)
        self.assertNotIn("1/memory_utilization", values)
        self.assertEqual(gpu._gpu_values(output, ["1"]), {
            key: value for key, value in values.items() if key.startswith("0/")})

    def test_failed_training_stops_sampler_and_preserves_error(self):
        workers = []
        def sample(stop, devices):
            workers.append(threading.current_thread())
            stop.wait(10)
        with patch.object(gpu, "_sample_gpus", sample), self.assertRaisesRegex(ValueError, "failure"):
            with gpu.gpu_monitor(1, {}):
                raise ValueError("failure")
        self.assertFalse(workers[0].is_alive())

    def test_missing_driver_does_not_interrupt_training(self):
        with patch.object(gpu.subprocess, "check_output", side_effect=FileNotFoundError):
            gpu._sample_gpus(threading.Event(), ["0"])
