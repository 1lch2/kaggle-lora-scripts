"""Dataset layout helpers shared by Studio and the generated Notebook."""
from pathlib import PurePosixPath
import re
import stat

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _zip_parts(name):
    parts = name.removesuffix("/").split("/")
    if ("\\" in name or ":" in name or any(p in ("", ".", "..") for p in parts)
            or not name.isprintable()):
        raise ValueError(f"ZIP 路径无效 {name!r}")
    return parts


def check_zip_encryption(info):
    # WinZip AES uses compression method 99. Bit 6 denotes strong encryption.
    if info.compress_type == 99 or info.flag_bits & 0x40:
        raise ValueError("仅支持传统 ZIP 加密（ZipCrypto），不支持 AES 或其他强加密")
    return bool(info.flag_bits & 1)


def zip_entries(archive):
    """Only normal, unambiguous members under a relative archive root."""
    files = {}
    for info in archive.infolist():
        name = info.filename
        # A Unicode Path extra field can replace a legacy name. Check both paths.
        if info.orig_filename != name:
            _zip_parts(info.orig_filename)
        parts = _zip_parts(name)
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError(f"ZIP 包含链接或特殊文件 {name}")
        check_zip_encryption(info)
        if info.is_dir() or any(p.startswith(".") or p == "__MACOSX" for p in parts):
            continue
        if name in files:
            raise ValueError(f"ZIP 包含重名文件 {name}")
        files[name] = info
    return files


def repeat_prefix(name):
    match = re.match(r"^([0-9]+)(?:_|$)", name)
    if not match:
        return None
    n = int(match[1])
    if not 1 <= n <= 1000:
        raise ValueError(f"目录 {name} 的重复次数需为 1–1000")
    return n


def image_folders(names, extension, prefer_json):
    paths = {PurePosixPath(p) for p in names}
    folders = {}
    for file in paths:
        if file.suffix.lower() not in IMAGE_TYPES or any(p.startswith(".") or p == "__MACOSX" for p in file.parts):
            continue
        parent = str(file.parent)
        folder = folders.setdefault(parent, dict(path=parent, count=0, missing=0))
        folder["count"] += 1
        if file.with_suffix(extension) not in paths and not (prefer_json and file.with_suffix(".json") in paths):
            folder["missing"] += 1
    return sorted(folders.values(), key=lambda f: f["path"])


def training_choices(names, extension, prefer_json):
    """Offer repeat siblings as one selection, retaining every individual directory."""
    if not re.fullmatch(r"\.[a-zA-Z0-9_-]+", extension):
        raise ValueError("请检查标签扩展名，如 .txt")
    folders = image_folders(names, extension, prefer_json)
    parents = {}
    for folder in folders:
        path = PurePosixPath(folder["path"])
        repeats = repeat_prefix(path.name)
        if not repeats:
            continue
        root = str(path.parent)
        item = parents.setdefault(root, dict(path=root, count=0, missing=0, groups=[]))
        item["groups"].append(dict(name=path.name, repeats=repeats, count=folder["count"]))
        item["count"] += folder["count"]
        item["missing"] += folder["missing"]
    archives = [dict(path=str(p), archive=True) for p in sorted(names)
                if str(p).lower().endswith(".zip") and not any(
                    part.startswith(".") or part == "__MACOSX" for part in PurePosixPath(p).parts)]
    return [*parents.values(), *archives, *folders]
