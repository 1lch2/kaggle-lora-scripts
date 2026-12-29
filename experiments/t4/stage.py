"""Start one sequential reader per mounted weight, overlapping runtime extraction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import time


def stage_weights(paths):
    root = Path(tempfile.mkdtemp(prefix="anima-t4-"))

    def copy(key):
        src = Path(paths[key])
        if not src.is_file():
            return key, str(src)
        dest = root / key / src.name
        dest.parent.mkdir()
        start = time.monotonic()
        with src.open("rb") as stream, dest.open("xb") as out:
            shutil.copyfileobj(stream, out, 8 << 20)
        if dest.stat().st_size != src.stat().st_size:
            raise IOError(f"未完整复制 {key}")
        print(f"T4_STAGE {key} {time.monotonic() - start:.2f}s", flush=True)
        return key, str(dest)

    with ThreadPoolExecutor(3) as workers:
        return dict(workers.map(copy, ("MODEL", "QWEN3", "VAE")))
