"""Run once with the synthetic fixture to build SM75 code, before the measured run."""
import time

config_dir = REPO / "configs/user"
warmup = BASE / "warmup"
for parent in ("studio", "studio_data"):
    extra = dict(CACHE_DIR=str(warmup / "cache"))
    if parent == "studio":
        extra.update(OUTPUT_DIR=str(warmup), RUN_NAME="compile", STEPS=1, SAVE_FORMAT="none")
    text = f"from kohakuengine import use_config\nuse_config('{parent}.py')\n"
    text += "".join(f"{k} = {v!r}\n" for k, v in extra.items())
    (config_dir / f"{parent}_warm.py").write_text(text, encoding="utf8")

print("MOSS_COMPILE begin", flush=True)
started = time.monotonic()
for stage in ("data/cache_text", "data/cache_latents", "train/moss"):
    mode = "studio" if stage == "train/moss" else "studio_data"
    run(["kogine", "run", f"scripts/{stage}.py", "--config", f"configs/user/{mode}_warm.py"])

# No model tensors, LoRAs, captions, embeddings or latents belong in this pack.
payload = WORK / "moss-compiled"
payload.mkdir()
archive = payload / "t4-kernels.pack"
counts = {}
with tarfile.open(archive, "w:gz", compresslevel=1) as pack:
    for name in KERNEL_DIRS.values():
        counts[name] = 0
        for file in (KERNEL_ROOT / name).rglob("*"):
            if file.is_file() and not file.is_symlink() and file.suffix != ".lock":
                pack.add(file, arcname=str(file.relative_to(KERNEL_ROOT)), recursive=False)
                counts[name] += 1
with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
details = dict(runtime=signature, arch="sm75", sha256=digest, files=sum(counts.values()),
               counts=counts, bytes=archive.stat().st_size)
(payload / "t4-manifest.json").write_text(json.dumps(details, indent=2))
print("MOSS_COMPILE done", round(time.monotonic()-started, 2), details, flush=True)

# Restore into the same path from the archived files. Training starts fresh with
# separate optimizer state, dataset caches and model processes.
KERNEL_ROOT.rename(warmup / "original-kernels")
restore_moss_kernels(payload)
print("MOSS_VALIDATION begin", flush=True)
