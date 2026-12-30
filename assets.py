"""List Kaggle datasets and stage only the files reviewed by the local user."""
import io
import json
import os
import re
import secrets
import shutil
import stat
import tempfile
import threading
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

from kaggle import api
from PIL import Image, ImageOps

from cloud.data_layout import IMAGE_TYPES, check_zip_encryption
import zip_passwords


def _pages(fetch):
    token = None
    seen = set()
    while True:
        page = fetch(token)
        yield page
        token = page.next_page_token
        if not token:
            break
        if token in seen:
            raise RuntimeError("Kaggle 返回了重复的分页标记，请稍后刷新")
        seen.add(token)


def list_sources():
    result = []
    for page in _pages(lambda token: api.dataset_list_with_response(
        mine=True, page_size=100, page_token=token
    )):
        for item in page.datasets or []:
            result.append(dict(ref=item.ref, title=item.title, bytes=item.total_bytes,
                               private=item.is_private))
    return result


def source_files(ref):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", ref):
        raise ValueError("请填写 owner/slug 格式的 Dataset 标识")
    result = []
    for page in _pages(lambda token: api.dataset_list_files(ref, page_token=token, page_size=200)):
        if page.error_message:
            raise ValueError(page.error_message)
        result.extend(dict(path=f.name, bytes=f.total_bytes) for f in (page.files or []))
    return result


@dataclass(frozen=True)
class _File:
    path: Path
    size: int
    modified: int
    identity: int

    @classmethod
    def snapshot(cls, path):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or path.resolve() != path:
            raise ValueError(f"不支持链接文件 {path.name}")
        return cls(path, info.st_size, info.st_mtime_ns, info.st_ino)

    def check(self):
        if not self.path.exists() or self != self.snapshot(self.path):
            raise ValueError(f"{self.path.name} 已更改，请重新扫描确认")


@dataclass(frozen=True)
class _Item:
    name: str
    file: _File
    txt: _File | None


_scans: dict[str, dict[str, _Item]] = {}
_lock = threading.Lock()


def _local_files(root):
    if root.is_file():
        yield root, None
        return

    def unreadable(exc):
        raise exc

    for folder, dirs, files in root.walk(on_error=unreadable):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")
                         and not (folder / d).is_symlink() and not (folder / d).is_junction())
        captions = {n[:-4].casefold(): folder / n for n in files if n.lower().endswith(".txt")}
        for name in sorted(files):
            if not name.startswith("."):
                yield folder / name, captions.get(Path(name).stem.casefold())


def scan_local(path, kind):
    """Treat a selected ZIP as a single opaque file. Only the Notebook opens it."""
    root = Path(path.strip().strip('"'))
    if (kind not in {"data", "model"} or not root.is_absolute() or root == root.parent
            or root.drive.startswith("\\") or ":" in str(root)[len(root.drive):]
            or not root.exists() or root.resolve() != root):
        raise ValueError("请选择本机绝对路径，不能是盘符根目录、网络路径或链接")
    if root.is_file() and kind == "data" and root.suffix.lower() == ".zip":
        file = _File.snapshot(root)
        if not file.size or root.name.startswith("."):
            raise ValueError("请选择非空且文件名不以点开头的 ZIP")
        entry = dict(path=root.name, name=root.name, bytes=file.size)
        return _register_scan({root.name: _Item(root.name, file, None)}, [entry], [], archive=True)
    if not root.is_dir() and (kind != "model" or root.suffix.lower() != ".safetensors"):
        raise ValueError("请选择训练集目录、训练集 ZIP、模型目录或单个 .safetensors 文件")
    base = root if root.is_dir() else root.parent
    items, names, files, warnings = {}, set(), [], []
    allowed = IMAGE_TYPES if kind == "data" else {".safetensors"}
    for source, caption in _local_files(root):
        suffix = source.suffix.lower()
        if suffix not in allowed:
            continue
        rel = source.relative_to(base).as_posix()
        txt = None
        try:
            file = _File.snapshot(source)
            if not file.size:
                raise ValueError("空文件")
            if kind == "data":
                if caption is None:
                    raise ValueError("缺少同名 .txt")
                txt = _File.snapshot(caption)
                if txt.size > 1024 * 1024:
                    raise ValueError("标签文件大于 1 MiB")
                text = txt.path.read_text(encoding="utf-8-sig").strip()
                if not text or "\x00" in text:
                    raise ValueError("标签为空或格式不正确")
                with Image.open(file.path, formats=("JPEG", "PNG", "BMP", "WEBP")) as image:
                    if image.width * image.height > Image.MAX_IMAGE_PIXELS:
                        raise ValueError("图片尺寸超过预览上限")
        except (ValueError, OSError, RuntimeError, Image.DecompressionBombError) as exc:
            warnings.append(f"跳过 {rel}（{exc}）")
            continue
        # Kohya matches captions by stem, even for two images with different extensions.
        original = source.stem
        stem = original
        index = 1
        # The Kaggle CLI silently omits dataset-cover-image.* from data uploads.
        while stem.casefold() in names or stem.casefold() == "dataset-cover-image":
            index += 1
            stem = f"{original}_{index}"
        names.add(stem.casefold())
        name = stem + suffix
        if index > 1:
            warnings.append(f"上传时将 {rel} 改为 {name}，避免重名或保留名称")
        items[rel] = _Item(name, file, txt)
        entry = dict(path=rel, name=name, bytes=file.size + (txt.size if txt else 0))
        if txt:
            entry["caption"] = text
        files.append(entry)
    if not files:
        warnings.append("没有找到有效图文对" if kind == "data" else "没有找到 .safetensors 模型")
    return _register_scan(items, files, warnings)


def _register_scan(items, files, warnings, archive=False):
    token = secrets.token_urlsafe(24)
    with _lock:
        if len(_scans) >= 16:
            del _scans[next(iter(_scans))]
        _scans[token] = items
    return dict(token=token, count=len(files), bytes=sum(f["bytes"] for f in files),
                files=files, warnings=warnings, archive=archive)


def _get_scan(token):
    with _lock:
        if token not in _scans:
            raise ValueError("预览已过期，请重新扫描")
        return _scans[token]


def preview(token, path):
    item = _get_scan(token).get(path)
    if not item or not item.txt:
        raise ValueError("只允许预览本次扫描中的训练图片")
    item.file.check()
    out = io.BytesIO()
    with Image.open(item.file.path) as image:
        image.thumbnail((384, 384))
        scaled = ImageOps.exif_transpose(image).convert("RGB")
        scaled.info.clear()
        scaled.save(out, "JPEG", quality=84)
    return out.getvalue(), "image/jpeg"


def _stage(original, target):
    if original.stat().st_mode & stat.S_IWRITE:
        try:
            os.link(original, target)
            return
        except OSError:
            pass  # Separate volumes or a filesystem without hard links.
    shutil.copyfile(original, target)


def _verify_zip_password(path, password):
    """Check one small encrypted member to its CRC without extracting files."""
    try:
        with zipfile.ZipFile(path) as archive:
            encrypted = [i for i in archive.infolist() if check_zip_encryption(i) and not i.is_dir()]
            if not encrypted:
                raise ValueError("这个 ZIP 未加密，请清空解压密码。工作台不会替原包加密。")
            with archive.open(min(encrypted, key=lambda i: i.file_size), pwd=password.encode("utf8")) as src:
                while src.read(65536):
                    pass
    except NotImplementedError:
        raise ValueError("ZIP 压缩方式不受支持，请使用标准 Deflate 压缩") from None
    except (RuntimeError, zipfile.BadZipFile, zlib.error, EOFError):
        raise ValueError("ZIP 解压密码错误或文件损坏，未上传") from None


def upload(token, slug, title, paths=None, *, zip_password=""):
    items = _get_scan(token)
    if not 6 <= len(slug) <= 50 or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug):
        raise ValueError("slug 需为 6–50 位小写字母、数字，单词之间可以用短横线")
    title = title.strip()
    if not 6 <= len(title) <= 50:
        raise ValueError("Dataset 标题需为 6–50 个字符")
    if paths is None:
        paths = list(items)
    if not isinstance(paths, list) or not paths or any(p not in items for p in paths):
        raise ValueError("只能上传本次扫描中选定的文件")
    selected = [items[p] for p in dict.fromkeys(paths)]
    username = api.get_config_value("username")
    if not username:
        raise ValueError("请先登录 Kaggle")
    ref = f"{username}/{slug}"
    metadata = {"id": ref, "title": title, "licenses": [{"name": "unknown"}]}
    originals = {f for item in selected for f in (item.file, item.txt) if f}
    for f in originals:
        f.check()
    zip_passwords.validate(zip_password)
    if zip_password:
        if len(selected) != 1 or not selected[0].name.lower().endswith(".zip"):
            raise ValueError("只有训练集 ZIP 可以设置解压密码")
        _verify_zip_password(selected[0].file.path, zip_password)
    cache = Path(__file__).resolve().parent / ".cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix="upload-") as temp:
        directory = Path(temp)
        for item in selected:
            target = directory / item.name
            _stage(item.file.path, target)
            if item.txt:
                _stage(item.txt.path, target.with_suffix(".txt"))
        for f in originals:
            f.check()
        (directory / "dataset-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        # The create-only API rejects occupied slugs; never fall back to dataset_create_version.
        result = api.dataset_create_new(temp, public=False, quiet=True, convert_to_csv=False)
        if not result or result.error or result.status.lower() == "error":
            raise RuntimeError((result and result.error) or "Kaggle 创建私有 Dataset 失败")
    with _lock:
        _scans.pop(token, None)
    response = {"ref": ref, "url": result.url or f"https://www.kaggle.com/datasets/{ref}"}
    if len(selected) == 1 and selected[0].name.lower().endswith(".zip"):
        try:
            zip_passwords.save(username, ref, selected[0].name, zip_password)
        except RuntimeError:
            response["warning"] = "上传已成功，但本机密码未更新。请在训练配置中检查 ZIP 解压密码。"
    return response
