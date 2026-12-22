"""Monitor Kohya's output directory from the Notebook, outside the training processes."""
from contextlib import contextmanager
import json
import re
import shutil
import threading
import zipfile
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory


def _complete_checkpoint(path, size):
    """Reject interrupted writes without loading tensors or unpickling torch files."""
    if path.suffix != ".safetensors":
        return zipfile.is_zipfile(path)  # torch.save writes its directory last.
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= min(size - 8, 100_000_000):
            return False
        try:
            header = json.loads(stream.read(length))
            end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
            return end > 0 and 8 + length + end == size
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            return False


@contextmanager
def checkpoint_monitor(folder, output_name, extension, publish, *, interval=1, timeout=90):
    """Queue complete epoch, step and final weights. Never wait for uploads between steps."""
    if publish is None:
        yield
        return

    pattern = re.compile(re.escape(output_name) + r"(?:-[0-9]{6,}|-step[0-9]{8,})?\." + re.escape(extension))
    done = threading.Event()
    stop = threading.Event()
    pending = Queue()
    seen = set()
    previous = {}

    def scan(staging, final):
        ready = []
        for path in folder.iterdir():
            if path in seen or not pattern.fullmatch(path.name) or path.is_symlink() or not path.is_file():
                continue
            try:
                stat = path.stat()
                version = stat.st_ino, stat.st_size, stat.st_mtime_ns
                stable = previous.get(path) == version
                previous[path] = version
                if not final and not stable:
                    continue
                if not _complete_checkpoint(path, stat.st_size):
                    if final:
                        print("跳过未完整写入的权重", path.name, flush=True)
                    continue
                # Retain the inode if Kohya prunes older files during a slow transfer.
                snapshot = staging / path.name
                try:
                    snapshot.hardlink_to(path)
                except OSError:
                    shutil.copyfile(path, snapshot)
                ready.append((stat.st_mtime_ns, snapshot))
                seen.add(path)
            except FileNotFoundError:
                continue
            except OSError as exc:
                print("无法暂存权重", path.name, type(exc).__name__, flush=True)
                seen.add(path)
        for _, snapshot in sorted(ready):
            pending.put(snapshot)

    def watch(staging):
        try:
            while not done.wait(interval):
                scan(staging, False)
            scan(staging, True)
        except Exception as exc:
            print("权重监控异常，训练继续。", type(exc).__name__, flush=True)
        finally:
            pending.put(None)

    def upload():
        try:
            with TemporaryDirectory(dir=folder, prefix=".checkpoints-") as tmp:
                watcher = threading.Thread(target=watch, args=(Path(tmp),), daemon=True)
                watcher.start()
                while not stop.is_set():
                    path = pending.get()
                    if path is None:
                        break
                    try:
                        publish(path)
                    except (Exception, SystemExit) as exc:
                        code = getattr(getattr(exc, "response", None), "status_code", "")
                        print("权重同步失败", path.name, type(exc).__name__, code,
                              "请检查私有 Dataset 写入权限、网络和空间，训练继续。", flush=True)
                    finally:
                        path.unlink(missing_ok=True)
        except Exception as exc:
            print("权重同步异常，训练继续。", type(exc).__name__, flush=True)

    worker = threading.Thread(target=upload, daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join(timeout)
        if worker.is_alive():
            stop.set()
            print("等待权重同步超时，未同步的文件请从任务 Output 下载。", flush=True)
