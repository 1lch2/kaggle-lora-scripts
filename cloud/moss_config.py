"""Build native configs for KohakuMossTrainer from Studio's validated selection."""
from pathlib import Path


def prepare_moss(base, repo, work, paths, plan, cfg, staged):
    # The Kohya source scans exactly one level. Keep only the selected image/label
    # pairs, including wrapped ZIPs, and apply each repeat prefix exactly once.
    data = base / "images"
    groups = plan["groups"] or [dict(name=".", repeats=cfg["dataset_repeats"])]
    for index, group in enumerate(groups):
        target = data / f"{group['repeats']}_group{index}"
        target.mkdir(parents=True)
        for image in images_in(Path(paths["IMAGE_DIR"]) / group["name"]):
            for file in (image, image.with_suffix(".txt")):
                (target / file.name).symlink_to(file)

    models = base / "models"
    for key, directory in (("MODEL", "diffusion_models"), ("QWEN3", "text_encoders"), ("VAE", "vae")):
        source = Path(staged.get(key, paths[key]))
        (models / directory).mkdir(parents=True)
        (models / directory / source.name.lower()).symlink_to(source)

    settings = plan["settings"]
    output = work / plan["output"]
    run_dir = output / cfg["output_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    train, dataset = render_files(plan, paths, run_dir)
    (run_dir / "train.toml").write_text(train + studio_comment(cfg, settings), encoding="utf8")
    (run_dir / "dataset.toml").write_text(dataset, encoding="utf8")

    caption = dict(template=settings["caption_template"])
    if caption["template"] == "tags":
        caption.update(shuffle=settings["shuffle_caption"], keep_first=settings["keep_tokens"],
                       tag_dropout=settings["caption_tag_dropout_rate"])

    # The T4 recipe needs online residual scaling. BF16 uses the upstream 24 GiB recipe.
    bf16 = settings["mixed_precision"] == "bf16"
    recipe = "recipes_lora_24g_bf16.py" if bf16 else "recipes_lora_16g_fp16.py"
    options = dict(
        WEIGHTS=str(models), BASE_PRECISION="auto", INT8_COMPUTE=False,
        DATASETS=[dict(source="kohya", path=str(data), repeat_prefix="first", txt_as=caption["template"])],
        TARGET_AREA=cfg["resolution"] ** 2, UPSCALE="never", BATCHING="count", BATCH_SIZE=cfg["train_batch_size"],
        CACHE_DIR=str(base / "cache"), CAPTION_VARIANTS=settings.get("caption_variants", 1), CAPTION=caption,
        TEXT_DROP=settings["caption_dropout_rate"], FLIP=settings["flip_aug"],
        TEXT_ENCODE=dict(precision="auto", dtype=settings["mixed_precision"], int8_compute=False),
        VAE_ENCODE=dict(compile="off", batch=1), VAE_DTYPE="fp32",
        NUM_WORKERS=1, DATA_SCAN_WORKERS=1, MEMORY_PROFILE="ckpt-resident",
        TUNE="off", OPTIMIZER="adamw8bit", WEIGHT_DECAY=settings["weight_decay"],
        SCHEDULE=dict(mode=cfg["lr_scheduler"], warmup=settings["lr_warmup_steps"], end=-1),
        GRAD_ACC=settings["gradient_accumulation_steps"], GRAD_CLIP=settings["max_grad_norm"],
        TIMESTEP=settings["timestep_sampling"], LOSS=settings["loss_type"],
        DIM=cfg["network_dim"], ALPHA=float(cfg["network_alpha"]), LR=cfg["learning_rate"],
        STEPS=settings["max_train_steps"], SEED=cfg["seed"], SAMPLE_EVERY=0,
        LOG_EVERY=1, METRICS_EVERY=1, METRICS_LEVEL="bench", PROGRESS=False,
        SAVE_EVERY=settings["save_every_n_steps"], KEEP_LAST=settings["keep_last"], SAVE_MINUTES=0,
        FINAL_CHECKPOINT=False, CHECKPOINT_EXPORT=True, SAVE_FORMAT="comfy",
        OUTPUT_DIR=str(output), RUN_NAME=cfg["output_name"])
    if bf16:
        options.update(PRECISION="bf16", FP16_FIX="none", MEMORY_PROFILE="balanced")
        options["TEXT_ENCODE"].update(memory="ring", ahead=8)
    # The base recipe's cutoff and uniform_mix are specific to MossTimestep.
    if options["TIMESTEP"] != "moss":
        options["TIMESTEP_KWARGS"] = {}
    cache = dict(
        TEXT_ENCODER="kohakumoss.encoders.text_encoder",
        TEXT_ENCODER_KWARGS=dict(path=str(models), device="cuda",
                                 plan=dict(memory="ring", host="file", batch=4)),
        IMAGE_ENCODER="kohakumoss.encoders.vae_encoder",
        IMAGE_ENCODER_KWARGS=dict(path=str(models), device="cuda"), ENCODE_BATCH=4)
    configs = repo / "configs/user"
    configs.mkdir(exist_ok=True)
    for name, parent, values in (
        ("studio", "../moss/recipes/" + recipe, options),
        ("studio_data", "studio.py", cache),
    ):
        source = f"from kohakuengine import use_config\nuse_config({parent!r})\n"
        source += "".join(f"{k} = {v!r}\n" for k, v in values.items())
        (configs / f"{name}.py").write_text(source, encoding="utf8")
    print("MOSS-Image Base ·", Path(paths["MODEL"]).name, "·", Path(paths["QWEN3"]).name,
          "· BF16 ·" if bf16 else "· FP16 online ·", options["STEPS"], "steps")
    return run_dir
