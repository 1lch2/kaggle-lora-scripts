# Prepare cached inputs on writable storage, leaving Kaggle Dataset mounts untouched.
def caption_text(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = [data.get(k) for k in ("quality", "count", "character", "series", "artist",
                                     "appearance", "tags", "environment", "nl")]
    if isinstance(data, str):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"不支持的标签结构 {path.name}")
    tags = [s.strip() for item in data for s in (item if isinstance(item, list) else [item])
            if isinstance(s, str) and s.strip()]
    if not tags:
        raise ValueError(f"没有有效的 JSON 标签 {path.name}")
    return ", ".join(tags)


def prepare_run(folder):
    paths = dict(PATHS)
    if PLAN["stage"]:
        import tempfile
        # Keep extra writable copies of ZIP inputs under the same cleanup scope.
        parent = PATHS["IMAGE_DIR"] if PLAN.get("archive") else None
        root = Path(tempfile.mkdtemp(prefix="lora-images-", dir=parent))
        for key in ("IMAGE_DIR", "reg_data_dir"):
            if key not in paths:
                continue
            groups = PLAN.get("groups") if key == "IMAGE_DIR" else None
            ext = PLAN["subset"]["caption_extension"]
            for group in groups or [{"name": "."}]:
                target = root / key / group["name"]
                target.mkdir(parents=True)
                for photo in images_in(Path(paths[key]) / group["name"]):
                    shutil.copyfile(photo, target / photo.name)
                    label = target / photo.with_suffix(ext).name
                    if PLAN["json_labels"] and photo.with_suffix(".json").is_file():
                        label.write_text(caption_text(photo.with_suffix(".json")), encoding="utf8")
                    elif photo.with_suffix(ext).is_file():
                        shutil.copyfile(photo.with_suffix(ext), label)
            paths[key] = str(root / key)
    if PLAN["prompt"] or "prompt_file" in paths:
        prompts = PLAN["prompt"]
        if "prompt_file" in paths:
            prompts = Path(paths["prompt_file"]).read_text(encoding="utf-8-sig")
        if PLAN["random_prompt"]:
            import random
            prompts = random.choice([p for p in prompts.splitlines() if p.strip() and not p.startswith("#")])
        (folder / "sample-prompts.txt").write_text(prompts + "\n", encoding="utf8")
    train, data = render_files(PLAN, paths, folder)
    if "STUDIO_CONFIG" in globals():
        train += studio_comment(STUDIO_CONFIG, PLAN["settings"])
    (folder / "dataset.toml").write_text(data, encoding="utf8")
    path = folder / "train.toml"
    path.write_text(train, encoding="utf8")
    return path
