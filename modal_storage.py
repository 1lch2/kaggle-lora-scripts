"""Move reviewed local selections to the current Modal workspace."""
from functools import lru_cache
from pathlib import Path, PurePosixPath
import secrets
import zipfile

from PIL import Image, WebPImagePlugin

import assets
from cloud.data_layout import IMAGE_TYPES, zip_entries, image_folders, repeat_prefix
from cloud.modal_spec import JOB_ID
from modal_runtime import ENV, workspace


def volume(name):
    import modal
    return modal.Volume.from_name(name, environment_name=ENV)


def models():
    from modal.volume import FileEntryType
    return sorted((dict(path=file.path.lstrip("/"), bytes=file.size)
                   for file in volume("lora-models").listdir("/", recursive=True)
                   if file.type == FileEntryType.FILE and file.path.lower().endswith(".safetensors")),
                  key=lambda file: file["path"])


def model_defaults():
    def group(folder, model, encoder, vae):
        return dict(model_ref="lora-models", vae_ref="lora-models", qwen3_ref="lora-models",
                    pretrained_model_name_or_path=f"{folder}/diffusion_models/{model}.safetensors",
                    qwen3=f"{folder}/text_encoders/{encoder}.safetensors",
                    vae=f"{folder}/vae/{vae}.safetensors")
    return dict(anima=group("anima", "anima-base-v1.0", "qwen_3_06b_base", "qwen_image_vae"),
                moss=group("moss-image", "moss_image_base_bf16", "qwen3.5_9b_bf16", "flux2-vae_small"))


def _selected(token, paths):
    scan = assets._get_scan(token)
    if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or p not in scan for p in paths):
        raise ValueError("请重新选择扫描到的文件")
    return {key: scan[key] for key in dict.fromkeys(paths)}


def _image_sizes(paths, archive=None):
    """Group dimensions by fixed samples and images using the form repeat count."""
    sizes = {}
    for path in paths:
        photo = PurePosixPath(path)
        if photo.suffix.lower() not in IMAGE_TYPES:
            continue
        repeats = repeat_prefix(photo.parent.name) if archive else None
        try:
            with archive.open(path) if archive else path.open("rb") as stream:
                # Pillow 13 opens the entire WebP payload by default. Its canvas fits in 30 bytes.
                header = stream.read(30)
                if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
                    size = WebPImagePlugin._get_size(header)
                    if not size or min(size) < 1:
                        return []
                else:
                    with Image.open(stream, formats=("JPEG", "PNG", "BMP")) as image:
                        size = image.size
        except (OSError, ValueError, NotImplementedError, Image.DecompressionBombError):
            # Never base an epoch on just the readable subset of an archive.
            return []
        counts = sizes.setdefault(size, [0, 0])
        if repeats is None:
            counts[1] += 1
        else:
            counts[0] += repeats
    return [[w, h, fixed, default] for (w, h), (fixed, default) in sizes.items()]


def _info(items, *, caption_extension=None, prefer_json=False):
    if not items:
        raise ValueError("训练集为空")
    size = 0
    archive = len(items) == 1 and items[0].name.lower().endswith(".zip")
    for item in items:
        if not archive and not item.txt:
            raise ValueError("训练集需要图文对或一个 ZIP")
        for file in (item.file, item.txt):
            if file:
                file.check()
                size += file.size
    # Check file snapshots above on every request, even when reusing local dimensions.
    return _selection_info(tuple(items), archive, size, caption_extension, prefer_json)


@lru_cache(maxsize=16)
def _selection_info(items, archive, size, caption_extension, prefer_json):
    preview = caption_extension is None
    if not archive:
        sizes = _image_sizes(item.file.path for item in items) if preview else []
        return dict(path=".", count=len(items), archive=False, bytes=size, image_sizes=sizes)

    item = items[0]
    try:
        with zipfile.ZipFile(item.file.path) as z:
            files = zip_entries(z)
            folders = image_folders(files, caption_extension or ".txt", prefer_json)
            sizes = _image_sizes(files, z) if preview else []
    except zipfile.BadZipFile:
        raise ValueError("训练集 ZIP 损坏") from None
    if not folders:
        raise ValueError("ZIP 内没有可用于训练的图片")
    if caption_extension and any(d["missing"] for d in folders):
        raise ValueError("ZIP 内缺少同名标签")
    fixed_samples = default_count = 0
    for folder in folders:
        repeats = repeat_prefix(PurePosixPath(folder["path"]).name)
        if repeats is None:
            default_count += folder["count"]
        else:
            fixed_samples += folder["count"] * repeats
    return dict(path=item.name, count=sum(d["count"] for d in folders), archive=True, bytes=size, image_sizes=sizes,
                zip_stats=dict(fixed_samples=fixed_samples, default_count=default_count))


def select_input(token, paths):
    # Freeze the exact selection so changing a different draft cannot change a pending upload.
    selected = _selected(token, paths)
    info = _info(list(selected.values()))
    key = "local/" + secrets.token_urlsafe(24)
    with assets._lock:
        if len(assets._scans) >= 16:
            del assets._scans[next(iter(assets._scans))]
        assets._scans[key] = selected
    return dict(ref=key, **info)


def _input_items(ref):
    if not ref.startswith("local/"):
        raise ValueError("请重新选择本机训练集")
    return list(assets._get_scan(ref).values())


def input_info(ref):
    return _info(_input_items(ref))


def upload_models(data):
    if data.get("confirm") is not True or data.get("kind") != "model" or data.get("workspace") != workspace():
        raise ValueError("请重新确认 Modal 模型上传及工作区")
    items = _selected(data["token"], data["paths"]).values()
    files = []
    for item in items:
        item.file.check()
        if not item.name.lower().endswith(".safetensors") or item.txt:
            raise ValueError("模型卷只接受 safetensors 文件")
        files.append("custom/" + item.name)
    with volume("lora-models").batch_upload(force=False) as batch:
        for item, file in zip(items, files):
            batch.put_file(item.file.path, "/" + file)
    return dict(ref="lora-models", files=files, url=f"https://modal.com/storage/{data['workspace']}/{ENV}")


def _check_id(job_id):
    if not JOB_ID.fullmatch(job_id):
        raise ValueError("无效的 Modal 任务 ID")


def stage(cfg, job_id):
    _check_id(job_id)
    items = _input_items(cfg["data_ref"])
    ext = cfg["advanced"].get("caption_extension", ".txt")
    info = _info(items, caption_extension=ext, prefer_json=cfg["advanced"].get("prefer_json_caption", False))
    if info["path"] != cfg["train_data_dir"] or info["archive"] != cfg["data_zip"]:
        raise ValueError("训练集选择已变化，请重新确认")
    if not info["archive"] and ext != ".txt":
        raise ValueError("本机文件夹扫描仅支持 .txt 标签，其他标签格式请使用 ZIP")
    available = {f["path"] for f in models() if f["bytes"]}
    for key in ("pretrained_model_name_or_path", "vae", "qwen3"):
        if cfg[key] not in available:
            raise ValueError("请检查 lora-models 中的权重文件 " + cfg[key])
    with volume("lora-inputs").batch_upload(force=False) as batch:
        for item in items:
            dst = f"/{job_id}/{item.name}"
            batch.put_file(item.file.path, dst)
            if item.txt:
                batch.put_file(item.txt.path, f"/{job_id}/{Path(item.name).stem}.txt")
    for item in items:
        item.file.check()
        if item.txt:
            item.txt.check()
    return info["count"]


def cleanup(job_id):
    _check_id(job_id)
    try:
        volume("lora-inputs").remove_file("/" + job_id, recursive=True)
    except FileNotFoundError:
        pass
    except Exception:
        return False
    return True
