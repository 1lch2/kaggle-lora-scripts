"""Keep T4 compiler artifacts separate from image, text, and model caches."""
import tarfile

KERNEL_ROOT = BASE / "t4-kernels"
KERNEL_DIRS = {
    "KOHAKUMOSS_KERNEL_CACHE": "kohakumoss",
    "LYCORIS_KERNEL_CACHE_DIR": "lycoris",
    "TILELANG_CACHE_DIR": "tilelang",
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
}
ENV.update({key: str(KERNEL_ROOT / name) for key, name in KERNEL_DIRS.items()})


def restore_moss_kernels(source):
    details = json.loads((source / "t4-manifest.json").read_text())
    if details["runtime"] != signature or details["arch"] != "sm75":
        print("T4 编译缓存与环境不匹配，改为按需编译", flush=True)
        return
    archive = source / "t4-kernels.pack"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != details["sha256"]:
            raise RuntimeError("T4 编译缓存校验失败")
    with tarfile.open(archive, "r:gz") as pack:
        pack.extractall(KERNEL_ROOT, filter="data")
    print("已恢复 T4 编译缓存", details["files"], "files", flush=True)


if KERNEL_REF:
    restore_moss_kernels(Path(mount(KERNEL_REF, ".")))
