from datetime import datetime, timezone
import hashlib, json, os, re, shutil, subprocess, sys, urllib.request, zipfile

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
ENTRIES = {"anima": "scripts/dev/anima_train_network.py", "sdxl": "vendor/sd-scripts/sdxl_train_network.py"}


def images_in(folder):
    return [p for p in Path(folder).iterdir() if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}]


def cleanup_training_zip():
    temp = globals().pop("_training_zip_temp", None)
    if temp:
        if PATHS["IMAGE_DIR"] == temp.name:
            PATHS["IMAGE_DIR"] = IMAGE_DIR
        temp.cleanup()


def unpack_training_zip(path):
    import tempfile
    import zlib
    global _training_zip_temp

    with zipfile.ZipFile(path) as archive:
        files = zip_entries(archive)
        ext = PLAN["subset"]["caption_extension"]
        folders = image_folders(files, ext, PLAN["json_labels"])
        if not folders or any(d["missing"] for d in folders):
            raise ValueError("ZIP 中没有图片，或部分图片缺少同名标签")
        groups = [dict(name=d["path"], count=d["count"],
                       repeats=repeat_prefix(Path(d["path"]).name) or REPEATS) for d in folders]
        selected = set()
        for name in files:
            photo = PurePosixPath(name)
            if photo.suffix.lower() not in IMAGE_TYPES:
                continue
            selected.add(name)
            label = str(photo.with_suffix(".json"))
            selected.add(label if PLAN["json_labels"] and label in files else str(photo.with_suffix(ext)))
        if any(files[name].flag_bits & 1 for name in selected):
            password = get_zip_password() if globals().get("get_zip_password") else None
            if not password:
                raise ValueError("训练集 ZIP 已加密，请设置对应的解压密码后重新提交")
            archive.setpassword(password.encode("utf-8"))
        _training_zip_temp = tempfile.TemporaryDirectory(prefix="lora-zip-")
        root = Path(_training_zip_temp.name)
        if sum(files[p].file_size for p in selected) > shutil.disk_usage(root).free:
            raise ValueError("临时磁盘空间不足，无法解压训练集")
        for name in sorted(selected):
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                with archive.open(files[name]) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)
            except NotImplementedError:
                raise ValueError("ZIP 压缩方式不受支持，请使用标准 Deflate 压缩") from None
            except (RuntimeError, zipfile.BadZipFile, zlib.error, EOFError):
                if files[name].flag_bits & 1:
                    raise ValueError("训练集 ZIP 解压密码错误或文件损坏") from None
                raise
        return root, groups


def check_inputs():
    for key, path in PATHS.items():
        if not Path(path).exists():
            raise ValueError(f"未找到 {key} 对应文件或目录")
    if PLAN.get("archive") and Path(PATHS["IMAGE_DIR"]).is_file():
        root, PLAN["groups"] = unpack_training_zip(PATHS["IMAGE_DIR"])
        PATHS["IMAGE_DIR"] = str(root)
    groups = PLAN.get("groups") or [dict(name=".", repeats=REPEATS)]
    ext = PLAN["subset"]["caption_extension"]
    count = samples = 0
    for group in groups:
        folder = Path(PATHS["IMAGE_DIR"]) / group["name"]
        photos = images_in(folder)
        if not photos or len(photos) != group.get("count", len(photos)):
            raise ValueError(f"请检查目录中的图片数量 {folder}")
        missing = [p.name for p in photos if not p.with_suffix(ext).is_file()
                   and not (PLAN["json_labels"] and p.with_suffix(".json").is_file())]
        if missing:
            raise ValueError(f"{folder} 有 {len(missing)} 张图片缺少标签，例如 {missing[:3]}")
        count += len(photos)
        samples += len(photos) * group["repeats"]
        print(f"{group['name']} · {len(photos)} 张 × {group['repeats']}")
    batch = NUM_GPUS * BATCH_SIZE * SETTINGS.get("gradient_accumulation_steps", 1)
    total = samples * (2 if "reg_data_dir" in PATHS else 1)
    print(f"{count} 张图，每轮 {samples} 个训练样本，单卡 batch size = {BATCH_SIZE}，有效批量 {batch}，"
          f"每轮约 {-(-total // batch)} 步（实际受分桶影响）")


try:
    check_inputs()
except BaseException:
    cleanup_training_zip()
    raise
