"""Restore the mounted private KohakuMossTrainer runtime, without pip or network."""
from concurrent.futures import ThreadPoolExecutor
import tempfile
import time

owner, slug = PACK_REF.split("/")
mounts = (INPUT / "datasets" / owner / slug, INPUT / owner / slug, INPUT / slug)
source = next((p for p in mounts if (p / "env-manifest.json").is_file()), None)
if source is None:
    raise RuntimeError(f"未挂载 MOSS 环境 Dataset {PACK_REF}，请检查 Add Input")
raw = (source / "env-manifest.json").read_bytes()
manifest = json.loads(raw)
files = manifest["files"]
names = {part["name"] for part in files}
required = {f"{part}-{REV[:12]}.pack" for part in ("core", "torch")}
if (manifest.get("revision") != REV or manifest.get("python") != "3.12"
        or not required <= names or len(names) != len(files)
        or not all(re.fullmatch(r"[a-z]+-" + REV[:12] + r"\.pack", name) for name in names)):
    raise RuntimeError("MOSS 环境清单与当前训练版本不匹配")


def restore_part(part):
    archive = source / part["name"]
    if archive.stat().st_size != part["size"]:
        raise RuntimeError(f"环境文件大小不符 {archive.name}")
    digest = hashlib.sha256()
    with archive.open("rb") as stream, tempfile.TemporaryFile(dir=BASE) as buf:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
            buf.write(chunk)
        if digest.hexdigest() != part["sha256"]:
            raise RuntimeError(f"环境校验失败 {archive.name}")
        buf.seek(0)
        subprocess.run(["tar", "-xzf", "-", "--no-same-owner", "--no-same-permissions",
                        "-C", str(BASE)], stdin=buf, check=True)
    print("已恢复", archive.name, flush=True)


signature = hashlib.sha256(raw).hexdigest()
ready = BASE / "dataset-installed"
if ready.is_file():
    if ready.read_text() != signature:
        raise RuntimeError("当前会话已加载另一份 MOSS 环境，请重启会话")
else:
    if REPO.exists() or venv.exists() or (BASE / "python").exists():
        raise RuntimeError("已有未完成的 MOSS 安装，请重启会话")
    started = time.monotonic()
    print("正在恢复 MOSS 私有 Dataset", source, flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(restore_part, files))
    print(f"校验和解压耗时 {time.monotonic() - started:.1f} 秒", flush=True)
if (not os.access(PYTHON, os.X_OK) or not os.access(venv / "bin/kogine", os.X_OK)
        or not Path(PYTHON).resolve().is_relative_to(BASE / "python")
        or not (REPO / "scripts/train/moss.py").is_file()):
    raise RuntimeError("MOSS 环境包不完整，请检查构建日志")
ready.write_text(signature)
ENV.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", UV_OFFLINE="1")
