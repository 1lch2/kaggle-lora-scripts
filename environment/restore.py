# 由 env_pack.attach 插入训练 Notebook。仅从已挂载的私有 Dataset 恢复。
from concurrent.futures import ThreadPoolExecutor
import tempfile
import time

owner, slug = PACK_REF.split("/")
mounts = (INPUT / "datasets" / owner / slug, INPUT / owner / slug, INPUT / slug)
source = next((p for p in mounts if (p / "env-manifest.json").is_file()), None)
if source is None:
    raise RuntimeError(f"未挂载环境 Dataset {PACK_REF}，请检查 Add Input")
raw = (source / "env-manifest.json").read_bytes()
manifest = json.loads(raw)
files = manifest["files"]
names = {f["name"] for f in files}
if (manifest["revision"] != REV or f"core-{REV[:12]}.pack" not in names
        or len(names) != len(files)
        or not all(re.fullmatch(r"[a-z]+-" + REV[:12] + r"\.pack", name) for name in names)):
    raise RuntimeError("环境清单与当前训练版本不匹配")

def restore_part(part):
    archive = source / part["name"]
    if archive.stat().st_size != part["size"]:
        raise RuntimeError(f"环境文件大小不符 {archive.name}")
    digest = hashlib.sha256()
    # 只读一次挂载盘。先校验本地临时文件，再交给 tar。
    with archive.open("rb") as stream, tempfile.TemporaryFile(dir=BASE) as buf:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
            buf.write(chunk)
        if digest.hexdigest() != part["sha256"]:
            raise RuntimeError(f"环境校验失败 {archive.name}")
        buf.seek(0)
        subprocess.run(["tar", "-xzf", "-", "--no-same-owner", "-C", str(BASE)], stdin=buf, check=True)
    print("已恢复", archive.name, flush=True)

ready = BASE / "dataset-installed"
signature = hashlib.sha256(raw).hexdigest()
if not (ready.is_file() and ready.read_text() == signature and PYTHON.is_file()):
    if ready.exists():
        raise RuntimeError("当前会话已加载另一份环境，请重启会话")
    print("正在恢复私有 Dataset", source, flush=True)
    started = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(restore_part, files))
    if not PYTHON.is_file() or not (REPO / ".extracted").is_file():
        raise RuntimeError("环境包不完整，请检查构建日志")
    ready.write_text(signature)
    print(f"校验和解压耗时 {time.monotonic()-started:.1f} 秒", flush=True)
print("训练解释器", PYTHON)
