import hashlib
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

BASE = Path(tempfile.mkdtemp(prefix="anima-tpu-"))
REPO = BASE / ("lora-scripts-next-" + REV)
PYTHON = REPO / "extensions/kohya/.venv/bin/python"
ENV = dict(os.environ, HF_HOME=str(BASE / "huggingface"), WANDB_DISABLED="true",
           PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1", ACCELERATE_USE_CPU="true",
           OMP_NUM_THREADS=str(min(16, os.cpu_count() or 1)))
for key in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
    ENV.pop(key, None)


def run(args, **kwargs):
    with subprocess.Popen(args, cwd=REPO, env=ENV, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, **kwargs) as process:
        try:
            for line in process.stdout:
                if line.strip():
                    print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, args)
        except KeyboardInterrupt:
            process.terminate()
            raise


def restore_part(part):
    archive = source / part["name"]
    if archive.stat().st_size != part["size"]:
        raise ValueError(archive.name)
    digest = hashlib.sha256()
    with archive.open("rb") as stream, tempfile.TemporaryFile(dir=BASE) as buf:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
            buf.write(chunk)
        if digest.hexdigest() != part["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {archive.name}")
        buf.seek(0)
        subprocess.run(["tar", "-xzf", "-", "--no-same-owner", "-C", str(BASE)], stdin=buf, check=True)
    print("Verified and restored", archive.name, flush=True)


def restore():
    manifest = json.loads((source / "env-manifest.json").read_text())
    parts = {item["name"]: item for item in manifest["files"]}
    expected = {name + "-" + REV[:12] + ".pack" for name in
                ("core", "torch", "cublas", "cudnn", "cufft", "cusolver", "cusparse", "nccl")}
    if manifest["revision"] != REV or set(parts) != expected or len(parts) != len(manifest["files"]):
        raise ValueError("环境清单与参考版本不匹配")
    if parts["core-" + REV[:12] + ".pack"]["sha256"] != "e01427c84b077ddee79f0d5914e5234f09ab33622ce9ee575e47dc1b038f982e":
        raise ValueError("Wrong lora-scripts-next environment")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(restore_part, parts.values()))
    if not PYTHON.is_file() or not (REPO / ".extracted").is_file():
        raise RuntimeError("Incomplete environment")
    print("lora-scripts-next", REV, flush=True)


def stage_weights():
    # Reading a remote safetensors file tensor by tensor can add minutes of latency.
    import shutil
    local = BASE / "weights"
    local.mkdir(exist_ok=True)

    def copy(key):
        src = Path(PATHS[key])
        dst = local / src.name
        with src.open("rb") as inp, dst.open("wb") as out:
            shutil.copyfileobj(inp, out, 8 << 20)
        if src.stat().st_size != dst.stat().st_size:
            raise OSError(f"Incomplete copy: {src.name}")
        print("Staged", key, dst.stat().st_size, flush=True)
        return key, str(dst)

    with ThreadPoolExecutor(3) as pool:
        return dict(PATHS, **dict(pool.map(copy, ("MODEL", "QWEN3", "VAE"))))
