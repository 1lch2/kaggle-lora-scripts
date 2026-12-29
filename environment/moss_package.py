"""Package just the trainer, venv and managed Python from a fresh CPU session."""
from concurrent.futures import ThreadPoolExecutor
import tempfile

run([PYTHON, "-c", """
import sys, torch, torchvision, kohakuengine, kohakumoss, kohakuvault, lycoris
assert sys.version_info[:2] == (3, 12)
assert torch.__version__.split('+')[0] == '2.13.0' and torch.version.cuda == '12.6'
print(sys.version, torch.__version__, torchvision.__version__)
"""])
roots = (REPO, venv, BASE / "python")
for root in roots:
    for link in root.rglob("*"):
        if link.is_symlink():
            target = link.resolve(strict=True)
            if not any(target.is_relative_to(p) for p in roots):
                raise RuntimeError(f"环境引用外部文件 {link}")
            if link.readlink().is_absolute():
                link.unlink()
                link.symlink_to(os.path.relpath(target, link.parent))
if not Path(PYTHON).resolve().is_relative_to(BASE / "python") or not (venv / "bin/kogine").is_file():
    raise RuntimeError("缺少独立 Python 或 kogine")
run([PYTHON, "-c", "import torch, kohakuengine; print(torch.__version__)"])

payload = Path(tempfile.mkdtemp(prefix="moss-runtime-"))
site = venv / "lib/python3.12/site-packages"
parts = {"core": roots}
for lib in ("torch", "triton", "tilelang", "nvidia/cublas", "nvidia/cudnn",
            "nvidia/cusparse", "nvidia/cufft", "nvidia/cusolver", "nvidia/nccl"):
    if (site / lib).is_dir():
        parts[lib.split("/")[-1]] = (site / lib,)


def compress(name):
    archive = payload / f"{name}-{TAG}.pack"
    exclude = ([f"--exclude={paths[0].relative_to(BASE)}" for key, paths in parts.items()
                if key != "core"] if name == "core" else [])
    run(["tar", "-I", "gzip -1", "-cf", str(archive), "-C", str(BASE), *exclude,
         *(str(p.relative_to(BASE)) for p in parts[name])])
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    print(archive.name, archive.stat().st_size, flush=True)
    return dict(name=archive.name, size=archive.stat().st_size, sha256=digest.hexdigest())


with ThreadPoolExecutor(3) as pool:
    files = list(pool.map(compress, parts))
manifest = dict(revision=REV, files=files, python="3.12")
(payload / "env-manifest.json").write_text(json.dumps(manifest, indent=2))
metadata = dict(id=DATASET_REF, title=f"MOSS Runtime {TAG}", licenses=[dict(name="unknown")])
(payload / "dataset-metadata.json").write_text(json.dumps(metadata))
print("环境包已生成", sum(f["size"] for f in files), "bytes", flush=True)
