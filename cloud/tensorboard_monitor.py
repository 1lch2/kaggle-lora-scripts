## 只在训练会话内启动 TensorBoard，通过 Kaggle 日志回传标量。
from datetime import datetime, timezone
import subprocess
import threading

if "stop_tensorboard" in globals():
    stop_tensorboard()
_tb_process = _tb_reader = TB_FOLDER = None

# TensorBoard 和 protobuf 使用 Kohya 的独立解释器，避免污染 Notebook 内核。
_tb_worker = r"""
import json, math, sys, threading
from pathlib import Path
from tensorboard import program
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from tensorboard.util import tensor_util

logdir = Path(sys.argv[1])
try:
    server = program.TensorBoard()
    server.configure(argv=["tensorboard", "--logdir", str(logdir), "--host", "127.0.0.1",
                           "--port", "0", "--load_fast=false", "--reload_interval", "5"])
    print("TensorBoard loopback", server.launch(), flush=True)
except Exception as exc:
    print("TensorBoard server unavailable:", type(exc).__name__, flush=True)

readers = {}
def drain():
    batch = {}
    for path in sorted(logdir.rglob("events.out.tfevents.*")):
        if path not in readers:
            readers[path] = LegacyEventFileLoader(str(path))
        for event in readers[path].Load():
            for item in event.summary.value:
                if item.HasField("simple_value"):
                    value = item.simple_value
                elif item.HasField("tensor") and item.metadata.plugin_data.plugin_name == "scalars":
                    value = float(tensor_util.make_ndarray(item.tensor).item())
                else:
                    continue
                if math.isfinite(value):
                    batch.setdefault(event.step, {})[item.tag] = value
    for step, values in sorted(batch.items()):
        print("LORA_TB " + json.dumps({"step": step, "values": values}, separators=(",", ":")), flush=True)

# 子进程 stdin 关闭表示训练结束。最后再读一次，包含训练器退出时刷盘的指标。
done = threading.Event()
def wait_for_parent():
    sys.stdin.read()
    done.set()

threading.Thread(target=wait_for_parent, daemon=True).start()
while not done.wait(3):
    drain()
drain()
"""


def _read_tensorboard(process):
    with process.stdout as lines:
        for line in lines:
            if line.startswith(("LORA_TB ", "TensorBoard ")):
                print(line.rstrip(), flush=True)
    if process.wait():
        print("TensorBoard 监控异常退出，训练继续。", flush=True)


def stop_tensorboard():
    global _tb_process, _tb_reader
    process, reader = _tb_process, _tb_reader
    _tb_process = _tb_reader = None
    if process is None:
        return
    try:
        process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
        if reader and reader.is_alive():
            reader.join(timeout=3)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("TensorBoard 停止异常", type(exc).__name__, flush=True)


def start_tensorboard(folder):
    global _tb_process, _tb_reader
    stop_tensorboard()
    try:
        logdir = folder / PLAN["logs"]
        logdir.mkdir(parents=True, exist_ok=True)
        _tb_process = subprocess.Popen(
            [str(PYTHON), "-u", "-c", _tb_worker, str(logdir)], cwd=REPO,
            env=dict(ENV, CUDA_VISIBLE_DEVICES=""), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
        )
        _tb_reader = threading.Thread(target=_read_tensorboard, args=(_tb_process,), daemon=True)
        _tb_reader.start()
    except Exception as exc:
        stop_tensorboard()
        print("无法启动 TensorBoard，训练继续。", type(exc).__name__, flush=True)


if RUN_TRAINING and PLAN["settings"].get("log_with") == "tensorboard":
    _tb_name = OUTPUT_NAME + "-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    _tb_root = WORK / PLAN["output"]
    for _tb_index in range(1000):
        _tb_candidate = _tb_root / (_tb_name if not _tb_index else f"{_tb_name}-{_tb_index}")
        try:
            _tb_candidate.mkdir(parents=True)
        except FileExistsError:
            continue
        except OSError as exc:
            print("无法创建 TensorBoard 目录", type(exc).__name__, flush=True)
            break
        TB_FOLDER = _tb_candidate
        start_tensorboard(TB_FOLDER)
        break
