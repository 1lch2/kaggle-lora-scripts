"""Resolve the mounted inputs without embedding account identifiers or paths."""
from pathlib import Path


def unique(paths, label):
    matches = list(paths)
    if len(matches) != 1:
        raise ValueError(f"{label} 应有唯一匹配，实际找到 {len(matches)} 个")
    return matches[0]


def resolve_inputs(root, plan, revision):
    root = Path(root)
    groups = plan["groups"]
    images = unique(
        (p.parent for p in root.rglob(groups[0]["name"])
         if all((p.parent / g["name"]).is_dir() for g in groups)),
        "训练集",
    )
    paths = {"IMAGE_DIR": str(images)}
    for key, filename in (
        ("MODEL", "anima-base-v1.0.safetensors"),
        ("VAE", "qwen_image_vae.safetensors"),
        ("QWEN3", "qwen_3_06b_base.safetensors"),
    ):
        paths[key] = str(unique(root.rglob(filename), key))
    runtime = unique(root.rglob("core-" + revision[:12] + ".pack"), "运行环境").parent
    return paths, runtime


def check_images(paths, plan):
    total = 0
    for group in plan["groups"]:
        folder = Path(paths["IMAGE_DIR"]) / group["name"]
        images = [p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}]
        if len(images) != group["count"]:
            raise ValueError(f"{folder.name} 图片数量与配置不符")
        if not all(p.with_suffix(plan["subset"]["caption_extension"]).is_file() for p in images):
            raise ValueError(f"{folder.name} 缺少对应的标签文件")
        total += len(images) * group["repeats"]
        print(folder.name, len(images), "×", group["repeats"])
    return total
