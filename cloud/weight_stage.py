"""Overlap reads of standalone Anima weights with Notebook environment setup."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import tempfile
import time


def _copy_weight(source, target):
    start = time.monotonic()
    target.parent.mkdir()
    try:
        with source.open("rb") as src, target.open("xb") as dest:
            shutil.copyfileobj(src, dest, 8 << 20)
        if target.stat().st_size != source.stat().st_size:
            raise OSError("权重复制不完整")
    except OSError:
        target.unlink(missing_ok=True)
        raise
    print(f"T4_STAGE {target.parent.name} {time.monotonic() - start:.2f}s", flush=True)
    return str(target)


class _WeightStage:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.directory = None
        self.copies = {}

    def result(self):
        staged = {}
        for key, future in self.copies.items():
            try:
                staged[key] = future.result()
            except OSError as exc:
                print(f"{key} 暂存失败，使用原挂载文件：{exc}", flush=True)
        return staged

    def close(self):
        self.pool.shutdown(cancel_futures=True)
        self.copies.clear()
        if self.directory:
            self.directory.cleanup()


def start_weight_stage(paths):
    stage = _WeightStage()
    try:
        sources = {}
        for key in ("MODEL", "QWEN3", "VAE"):
            if key not in paths:
                continue
            src = Path(paths[key])
            if (src.suffix.lower() == ".safetensors" and src.is_file()
                    and not re.search(r"-\d+-of-\d+", src.stem, re.I)):
                sources[key] = src
        if not sources:
            return stage
        # 环境包的压缩临时文件、解压目录及训练缓存也使用同一个临时盘。
        required = sum(src.stat().st_size for src in sources.values()) + (20 << 30)
        if shutil.disk_usage(tempfile.gettempdir()).free < required:
            print("临时盘剩余空间不足以同时暂存权重和安装环境，使用原挂载文件", flush=True)
            return stage
        stage.directory = tempfile.TemporaryDirectory(prefix="anima-weights-", ignore_cleanup_errors=True)
        for key, src in sources.items():
            dest = Path(stage.directory.name) / key / src.name
            stage.copies[key] = stage.pool.submit(_copy_weight, src, dest)
    except (OSError, RuntimeError) as exc:
        stage.close()
        print(f"无法启动权重暂存，使用原挂载文件：{exc}", flush=True)
    return stage
