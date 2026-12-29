"""Sample the GPUs assigned to this training run once per Notebook, outside DDP."""
from contextlib import contextmanager
import json
import math
import subprocess
import threading
import time


_GPU_FIELDS = {
    "memory_used": "memory.used",
    "memory_total": "memory.total",
    "utilization": "utilization.gpu",
    "power": "power.draw",
    "temperature": "temperature.gpu",
    "clock": "clocks.current.sm",
    "memory_utilization": "utilization.memory",
}


def _gpu_values(output, devices):
    values = {}
    for row in output.splitlines():
        columns = [v.strip() for v in row.split(",")]
        if len(columns) < 3:
            continue
        index, uuid = columns[:2]
        for slot, device in enumerate(devices):
            if device != index and not (device.startswith("GPU-") and uuid.startswith(device)):
                continue
            for key, raw in zip(_GPU_FIELDS, columns[2:]):
                try:
                    value = float(raw)
                except ValueError:  # N/A or [Not Supported]
                    continue
                if math.isfinite(value):
                    values[f"{slot}/{key}"] = value
    return values


def _sample_gpus(stop, devices):
    command = ["nvidia-smi", "--query-gpu=index,uuid," + ",".join(_GPU_FIELDS.values()),
               "--format=csv,noheader,nounits"]
    start = time.monotonic()
    while not stop.is_set():
        tick = time.monotonic()
        try:
            output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=4)
        except (OSError, subprocess.CalledProcessError):
            return
        except subprocess.TimeoutExpired:
            output = ""
        values = _gpu_values(output, devices)
        if values and not stop.is_set():
            sample = {"step": round(tick - start), "values": values}
            print("LORA_GPU " + json.dumps(sample, separators=(",", ":")), flush=True)
        stop.wait(5 - (time.monotonic() - tick))


@contextmanager
def gpu_monitor(count, env):
    visible = env.get("CUDA_VISIBLE_DEVICES")
    devices = [v.strip() for v in visible.split(",")[:count]] if visible else list(map(str, range(count)))
    stop = threading.Event()
    worker = threading.Thread(target=_sample_gpus, args=(stop, devices), daemon=True)
    try:
        worker.start()
    except RuntimeError:
        yield
        return
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=5)
