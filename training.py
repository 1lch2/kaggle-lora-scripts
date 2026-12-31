"""Validate and compile the Studio settings for each training engine."""
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import tomllib

SCHEMAS = json.loads(Path(__file__).with_name("training_schema.json").read_text(encoding="utf8"))
BASIC = ("network_dim", "network_alpha", "train_batch_size", "max_train_epochs",
         "optimizer_type", "lr_scheduler", "learning_rate", "seed", "resolution")
MANAGED = set(BASIC) | {"model_train_type", "pretrained_model_name_or_path", "vae", "qwen3",
                       "output_name", "train_data_dir"}
PATHS = {"network_weights", "llm_adapter_path", "resume", "reg_data_dir", "t5_tokenizer_path", "prompt_file"}
DATA = {"enable_bucket", "min_bucket_reso", "max_bucket_reso", "bucket_reso_steps", "bucket_no_upscale"}
SUBSET = {"caption_extension", "shuffle_caption", "keep_tokens", "keep_tokens_separator", "flip_aug",
          "color_aug", "random_crop", "caption_dropout_rate", "caption_dropout_every_n_epochs",
          "caption_tag_dropout_rate"}
# The MOSS adapter trains for a fixed step count. Epochs only exist in the shared Studio form.
MOSS_DEFAULTS = dict(resolution=1024, height=0, train_batch_size=1, num_gpus=1, max_train_epochs=1,
                     optimizer_type="AdamW8bit", lr_scheduler="constant", checkpoint_sync=False)
MOSS_FILES = dict(pretrained_model_name_or_path="moss_image_base_bf16.safetensors",
                  qwen3="qwen3.5_9b_int8_convrot.safetensors", vae="flux2-vae_small.safetensors")
MOSS_DIT_FILES = (MOSS_FILES["pretrained_model_name_or_path"], "moss_image_base_int8_convrot.safetensors")
MOSS_MODAL_FILES = dict(MOSS_FILES, qwen3="qwen3.5_9b_bf16.safetensors")


def _moss_number(key, label, default, description="", **limits):
    return dict(key=key, type="number", label=label, defaultValue=default, required=True,
                description=description, conditions=[], min=0) | limits


def _moss_choice(key, label, options):
    return dict(key=key, type="string", label=label, defaultValue=next(iter(options)), conditions=[],
                options=[dict(value=value, label=name) for value, name in options.items()])


# KohakuMossTrainer is independent of the generated Kohya schemas.
_tags = [dict(key="caption_template", value="tags")]
SCHEMAS["moss"] = [
    dict(title="训练与优化", fields=[
        _moss_choice("optimizer_type", "优化器", {"AdamW8bit": "AdamW8bit"}),
        _moss_choice("lr_scheduler", "学习率计划", {"constant": "恒定", "cosine": "余弦衰减"}),
        _moss_number("max_train_steps", "最大训练步数", 20, "按优化器更新次数结束训练。", min=1),
        _moss_number("gradient_accumulation_steps", "梯度累积步数", 1,
                     "每次更新前累积的批次数，Kaggle 单卡 Batch Size 固定为 1。", min=1),
        _moss_number("lr_warmup_steps", "学习率预热步数", 0, "须小于最大训练步数，0 关闭预热。"),
        _moss_number("max_grad_norm", "梯度裁剪阈值", 1.0, "0 关闭梯度裁剪。", step=0.01),
        _moss_number("weight_decay", "权重衰减", 0.01, step=0.001),
        _moss_choice("timestep_sampling", "时间步采样",
                     {"moss": "MOSS 默认", "uniform": "均匀分布", "logit_normal": "Logit-Normal"}),
        _moss_choice("loss_type", "损失函数", {"mse": "MSE", "huber": "Huber", "l1": "L1"}),
    ]),
    dict(title="文本与图像", fields=[
        _moss_choice("caption_template", "TXT 文本格式", {"tags": "逗号分隔的标签", "nl": "自然语言"}),
        dict(key="shuffle_caption", type="boolean", label="打乱标签", defaultValue=False, conditions=_tags),
        _moss_number("keep_tokens", "保留开头标签数", 0, "保留的标签不参与打乱和逐标签丢弃。", conditions=_tags),
        _moss_number("caption_tag_dropout_rate", "单个标签丢弃概率", 0.0, max=1, step=0.01, conditions=_tags),
        _moss_number("caption_variants", "每张图的标签缓存份数", 1,
                     "打乱或丢弃标签时，训练从预先生成的多个版本中抽取。份数越多，缓存耗时越长。",
                     min=1, conditions=_tags),
        _moss_number("caption_dropout_rate", "整段文本丢弃概率", 0.1,
                     "训练时改用空提示词嵌入的概率。", max=1, step=0.01),
        dict(key="flip_aug", type="boolean", label="随机水平翻转", defaultValue=False, conditions=[],
             description="额外缓存每张图片的水平翻转版本。"),
    ]),
    dict(title="保存与导出", fields=[
        _moss_number("save_every_n_steps", "每隔多少步保存", 0,
                     "0 仅导出最终 LoRA。开启后按步在 Notebook Output 保存检查点和对应 LoRA。"),
        _moss_number("keep_last", "保留最近的检查点份数", 3, "按步保存时生效。0 保留全部，不影响最终 LoRA。"),
    ]),
]
# Keep the old Kaggle profile for existing presets. Never write caches on a read-only mount.
DEFAULTS = dict(mixed_precision="fp16", save_precision="fp16", save_every_n_epochs=1,
                unet_lr="", text_encoder_lr="", network_train_unet_only=True, gradient_checkpointing=True,
                cache_text_encoder_outputs=True, cache_text_encoder_outputs_to_disk=False,
                cache_latents_to_disk=False, bucket_no_upscale=False, persistent_data_loader_workers=False,
                max_bucket_reso="", output_dir="lora", logging_dir="logs", gradient_accumulation_steps=1,
                prefer_json_caption=False, clip_skip="")
# These choices are present in Mikazuki but absent/ignored in the pinned training scripts.
BLOCKED = {"mixed_precision": {"bf16"}, "attn_mode": {"flash", "sageattn"},
           "lora_type": {"lora_fa", "vera"}, "sdxl_prediction_type": {"rectified_flow"}}
UNAVAILABLE = {"full_bf16": "T4 不支持 BF16 混合精度", "wandb_api_key": "只记录离线 W&B 日志，不收集 API 密钥"}
for key in ("fp8_base", "fp8_base_unet", "pissa_init", "enable_debug_options"):
    UNAVAILABLE[key] = "当前固定版本的 Anima 训练入口不支持此项"
HELP = {
    "output_dir": "在 /kaggle/working 下创建独立任务目录，填写相对目录名。",
    "logging_dir": "任务输出下的相对日志目录。",
    "log_with": "选择 TensorBoard 后可在任务记录中查看训练曲线。W&B 仅使用离线模式。",
    "attn_mode": "默认使用 PyTorch SDPA。选择 xformers 需同时打开拆分 attention。",
    "max_bucket_reso": "留空时取较长边的两倍。",
    "base_weights": "每行填写 owner/slug/文件路径，自动挂载对应的 Dataset。",
    "prompt_file": "填写 owner/slug/文件.txt，使用该文件替代下方提示词。",
    "prefer_json_caption": "优先将同名 JSON 中的标签转换为训练文本，缺失时使用标签扩展名指定的文件。",
    "save_every_n_epochs": "每 N 轮保存，清空可仅按步数保存。",
    "unet_lr": "留空沿用总学习率。", "text_encoder_lr": "留空沿用总学习率。",
}
CUSTOM = {"max_grad_norm": float, "max_train_steps": int, "save_last_n_steps": int,
          "save_last_n_epochs": int, "save_last_n_steps_state": int, "sample_every_n_steps": int,
          "lr_scheduler_power": float, "huber_c": float, "huber_schedule": str,
          "min_timestep": int, "max_timestep": int, "noise_offset_random_strength": bool,
          "adaptive_noise_scale": float, "ip_noise_gamma": float, "ddp_static_graph": bool,
          "max_data_loader_n_workers": int, "caption_prefix": str, "caption_suffix": str,
          "caption_separator": str, "enable_wildcard": bool}
HELP["ui_custom_params"] = "补充 TOML 参数，每行 key = value。可用字段 " + "、".join(CUSTOM)
for engine, groups in SCHEMAS.items():
    for group in groups:
        for field in group["fields"]:
            k = field["key"]
            if k in MANAGED:
                field["managed"] = True
            if k in DEFAULTS:
                field["defaultValue"] = DEFAULTS[k]
            if k == "gradient_accumulation_steps":
                field["label"] += "（1 为关闭）"
            if k == "no_half_vae" and engine == "sdxl":
                field["defaultValue"] = True
            if k in PATHS:
                field["description"] = "填写 owner/slug/相对路径，自动挂载 Dataset。" + field.get("description", "")
            if k in HELP:
                field["description"] = HELP[k]
            if k in UNAVAILABLE:
                field.update(disabled=True, required=False, description=UNAVAILABLE[k])
            for option in field.get("options", []):
                if option["value"] in BLOCKED.get(k, ()):
                    option["disabled"] = True
            if k in {"qwen3_max_token_length", "t5_max_token_length", "max_token_length",
                     "save_every_n_epochs", "sample_every_n_epochs", "sample_width", "sample_height",
                     "bucket_reso_steps", "min_bucket_reso", "max_bucket_reso"}:
                field["min"] = 1
            if k in {"caption_dropout_rate", "caption_tag_dropout_rate", "network_dropout"}:
                field.update(min=0, max=1)
            if k == "lr_warmup_steps":
                field["min"] = 0
            if k in {"sample_cfg", "sigmoid_scale", "discrete_flow_shift", "prior_loss_weight", "noise_offset",
                     "min_snr_gamma", "multires_noise_discount"}:
                field["step"] = 0.01
            if k == "attn_mode":
                field["options"][0]["label"] = "自动 · SDPA"


def _modal_schemas():
    schemas = deepcopy({engine: SCHEMAS[engine] for engine in ("anima", "moss")})
    excluded = PATHS | {"enable_base_weight", "base_weights", "base_weights_multiplier", "dim_from_weights",
                        "full_fp16", "full_bf16"}
    for group in schemas["anima"]:
        group["fields"] = [f for f in group["fields"] if f["key"] not in excluded]
        for f in group["fields"]:
            if f["key"] == "mixed_precision":
                f.update(defaultValue="bf16", options=[dict(value="bf16", label="BF16")],
                         description="Modal 单卡训练使用 BF16 混合精度。")
            if f["key"] == "save_precision":
                f["defaultValue"] = "bf16"
            if f["key"] == "save_state":
                f.update(defaultValue=True, description="将优化器等训练状态保存到独立的检查点 Volume。")
            if f["key"] == "output_dir":
                f["description"] = "任务目录下的相对输出路径。"
    for group in schemas["moss"]:
        for f in group["fields"]:
            if f["key"] == "save_every_n_steps":
                f["defaultValue"] = 10
                f["description"] = "0 仅导出最终 LoRA。开启后按步保存训练状态和 LoRA 到独立的检查点 Volume。"
    return schemas


_MODAL_SCHEMAS = _modal_schemas()


def schemas_for(provider):
    return _MODAL_SCHEMAS if provider == "modal" else SCHEMAS


def fields(engine, provider=None):
    return [f for group in schemas_for(provider)[engine] for f in group["fields"]]


def validate(f, v):
    k = f["key"]
    if v == "" and f["type"] != "boolean" and not (f.get("options") and f.get("defaultValue")):
        return
    if f.get("options") and not any(v == o["value"] and not o.get("disabled") for o in f["options"]):
        raise ValueError(f"{k} 的选项不受当前训练入口或算力配置支持")
    if f["type"] == "boolean":
        ok = type(v) is bool
    elif f["type"] == "number":
        ok = (type(v) in (int, float) and math.isfinite(v) and f.get("min", -1e15) <= v <= f.get("max", 1e15)
              and (f.get("step", 1) < 1 or int(v) == v))
    elif f["type"] == "array":
        ok = isinstance(v, list) and all(isinstance(s, str) and re.fullmatch(r"[\w.]+\s*=.+", s) for s in v)
    else:
        ok = isinstance(v, str) and all(c.isprintable() or c in "\n\r\t" for c in v)
    if not ok:
        raise ValueError(f"请检查 {f['label']}（{k}）的格式和范围")


def active(c):
    """Select only active branches. UI state may retain values for other branches."""
    schema = fields(c["engine"], c.get("provider"))
    supplied = c["advanced"]
    allowed = {f["key"] for f in schema if not any(f.get(k) for k in ("managed", "hidden", "disabled"))}
    if not isinstance(supplied, dict) or supplied.keys() - allowed:
        raise ValueError("高级参数含未识别或不可修改的字段，请检查预设")
    values = {k: c[k] for k in BASIC}
    values["model_train_type"] = c["engine"] + "-lora"
    result = {}
    for f in schema:
        k = f["key"]
        if f.get("managed"):
            if k in ("optimizer_type", "lr_scheduler"):
                validate(f, values[k])
            continue
        if f.get("disabled") or f.get("hidden") and f["type"] != "const":
            continue
        if any(values.get(d["key"]) not in (d["value"] if isinstance(d["value"], list) else [d["value"]])
               for d in f["conditions"]):
            continue
        if f["type"] == "const":
            value = f["constValue"]
        else:
            value = supplied.get(k, f.get("defaultValue", False if f["type"] == "boolean" else ""))
            if c["engine"] == "moss" and f["type"] == "number":
                if value == "" or f.get("step", 1) == 1 and type(value) is not int:
                    raise ValueError(f"请检查 {f['label']}（{k}）的格式和范围")
            validate(f, value)
        values[k] = value
        if value not in (None, "", []):
            result[k] = value
    if c["engine"] == "moss":
        for k, value in MOSS_DEFAULTS.items():
            if k == "train_batch_size" and c.get("provider") == "modal":
                continue
            if k not in ("lr_scheduler", "resolution") and c[k] != value:
                raise ValueError(f"MOSS-Image 当前仅支持 {k} = {value}")
        if c["resolution"] > 1024:
            raise ValueError("MOSS-Image 的目标分辨率上限为 1024")
        if result["lr_warmup_steps"] >= result["max_train_steps"]:
            raise ValueError("学习率预热步数必须小于最大训练步数")
        result.update(output_dir="lora", logging_dir="logs", caption_extension=".txt")
    return result


def check(c, a):
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    if c["engine"] == "moss":
        # Applying the online fix to Heal or weights with the fix baked in is incorrect.
        modal = c.get("provider") == "modal"
        for key, name in (MOSS_MODAL_FILES if modal else MOSS_FILES).items():
            names = MOSS_DIT_FILES if not modal and key == "pretrained_model_name_or_path" else (name,)
            require(not c[key] or Path(c[key]).name.lower() in names, f"MOSS-Image 请选择 {' 或 '.join(names)}")
        return
    for k in ("output_dir", "logging_dir"):
        require(re.fullmatch(r"[\w-]+(?:/[\w-]+)*", a.get(k, "")), f"{k} 请填写相对目录，仅使用字母、数字、汉字、短横线或下划线")
    require(re.fullmatch(r"\.[a-zA-Z0-9_-]+", a.get("caption_extension", "")), "标签扩展名示例 .txt 或 .caption")
    require(not (a.get("network_train_unet_only") and a.get("network_train_text_encoder_only")), "不能同时选择仅训练 U-Net 和仅训练文本编码器")
    if a.get("cache_text_encoder_outputs") or a.get("cache_text_encoder_outputs_to_disk"):
        require(a.get("network_train_unet_only"), "缓存文本编码器输出时，必须仅训练 DiT / U-Net")
        require(not (a.get("shuffle_caption") or a.get("caption_tag_dropout_rate") or
                     c["engine"] == "sdxl" and (a.get("caption_dropout_rate") or a.get("caption_dropout_every_n_epochs"))),
                "标签打乱或丢弃与文本缓存冲突，请关闭文本编码器缓存及其磁盘缓存")
    if a.get("cache_latents") or a.get("cache_latents_to_disk"):
        require(not (a.get("random_crop") or a.get("color_aug")), "随机裁剪、颜色增强需要关闭 Latent 缓存及其磁盘缓存")
    require(sum(bool(a.get(k)) for k in ("blocks_to_swap", "cpu_offload_checkpointing", "unsloth_offload_checkpointing")) <= 1,
            "块交换、CPU 卸载和 Unsloth 卸载只能启用一项")
    require(not (a.get("multires_noise_iterations") and a.get("noise_offset")), "多尺度噪声与噪声偏移不能同时启用")
    require(not a.get("full_fp16") or a.get("mixed_precision") == "fp16", "完全 FP16 需要 FP16 混合精度")
    require(a.get("vae_chunk_size", 0) % 2 == 0, "VAE 分块大小必须是偶数")
    require(not a.get("sdpa") or not a.get("xformers"), "SDPA 与 xformers 只能启用一个")
    require(a.get("attn_mode") != "xformers" or a.get("split_attn"), "Anima 使用 xformers 需要开启拆分 attention")
    require(a.get("tlora_min_rank", 0) <= c["network_dim"], "T-LoRA 最小维度不能超过 Rank")
    require(not a.get("dim_from_weights") or a.get("network_weights"), "自动推断 Rank 需要指定已有权重")
    require(not a.get("enable_block_weights") or a.get("network_module") == "networks.lora", "分层学习率仅适用于 networks.lora")
    if a.get("enable_bucket"):
        step = a.get("bucket_reso_steps", 64)
        require(step % (16 if c["engine"] == "anima" else 32) == 0, "请核对分桶步长，Anima 需要 16 的倍数，SDXL 需要 32 的倍数")
        require(a.get("min_bucket_reso", 256) <= a.get("max_bucket_reso", max(c["resolution"], c["height"])*2), "最小分桶尺寸不能超过最大值")
    if a.get("enable_preview") and not a.get("prompt_file"):
        require(a.get("positive_prompts", "").strip(), "启用预览时请提供提示词或提示词文件")
        require(all(k in a for k in ("sample_every_n_epochs", "sample_width", "sample_height",
                                     "sample_cfg", "sample_steps", "sample_seed")), "请填写预览尺寸、步数、种子、CFG 和间隔")


def lines(text):
    return [s.strip() for s in text.splitlines() if s.strip()]


def path_parts(path):
    path = path.strip().removeprefix("/kaggle/input/datasets/")
    if not re.fullmatch(r"[\w-]+/[\w-]+(?:/[^\r\n:\\]+)?", path, re.ASCII) or any(p in (".", "..", "") for p in path.split("/")):
        raise ValueError("附加输入路径应为 owner/slug/相对路径")
    owner, slug, *parts = path.split("/")
    return owner + "/" + slug, "/".join(parts) or "."


def extra_inputs(a):
    refs = {k: path_parts(a[k]) for k in sorted(PATHS) if a.get(k)}
    if a.get("enable_base_weight"):
        paths = lines(a.get("base_weights", ""))
        if not paths:
            raise ValueError("启用基础权重时需填写 LoRA 路径")
        refs.update({f"base_{i}": path_parts(p) for i, p in enumerate(paths)})
    return refs


def number(value, key):
    try:
        n = float(value)
    except ValueError as ex:
        raise ValueError(f"{key} 请填写数字") from ex
    if not math.isfinite(n):
        raise ValueError(f"{key} 请填写有限数值")
    return n


def prompt(a, anima):
    if not a.get("enable_preview") or a.get("prompt_file"):
        return ""
    negative = " ".join(a.get("negative_prompts", "").splitlines())
    args = (f" --n {negative} --w {a['sample_width']} --h {a['sample_height']} --l {a['sample_cfg']}"
            f" --s {a['sample_steps']} --d {a['sample_seed']}")
    return "\n".join(p + args + (" --ss euler" if anima else "") for p in lines(a["positive_prompts"]))


def compile_options(c):
    a = active(c)
    check(c, a)
    if c["engine"] == "moss":
        modal = c.get("provider") == "modal"
        settings = {k: c[k] for k in BASIC if k not in ("resolution", "max_train_epochs")}
        settings.update({k: v for k, v in a.items() if k not in ("output_dir", "logging_dir", "caption_extension")})
        settings.update(model_train_type="moss-lora", output_name=c["output_name"],
                        mixed_precision="bf16" if modal else "fp16", fp16_fix="none" if modal else "online",
                        network_train_unet_only=True,
                        cache_latents=True, cache_text_encoder_outputs=True, gradient_checkpointing=True)
        dataset = dict(batch_size=c["train_batch_size"], resolution=c["resolution"],
                       enable_bucket=True, bucket_no_upscale=True)
        subset = dict(caption_extension=a["caption_extension"], num_repeats=c["dataset_repeats"])
        return settings, dataset, subset, a
    anima = c["engine"] == "anima"
    dataset = {k: v for k, v in a.items() if k in DATA}
    dataset.update(batch_size=c["train_batch_size"], resolution=[c["resolution"], c["height"]] if c["height"] else c["resolution"])
    dataset.setdefault("max_bucket_reso", max(c["resolution"], c["height"]) * 2)
    subset = {k: v for k, v in a.items() if k in SUBSET}
    subset["num_repeats"] = c["dataset_repeats"]
    settings = {k: c[k] for k in BASIC if k != "resolution"}
    settings["output_name"] = c["output_name"]
    controls = DATA | SUBSET | PATHS | {"output_dir", "logging_dir", "prefer_json_caption", "enable_preview",
        "enable_base_weight", "base_weights", "base_weights_multiplier", "enable_block_weights", "network_args_custom",
        "optimizer_args_custom", "prodigy_d0", "prodigy_d_coef", "ui_custom_params", "randomly_choice_prompt",
        "positive_prompts", "negative_prompts", "sample_cfg", "sample_width", "sample_height", "sample_steps",
        "sample_seed", "sample_scheduler", "sdxl_prediction_type", "dylora_unit"}
    settings.update({k: v for k, v in a.items() if k not in controls})
    if anima:
        settings.setdefault("attn_mode", "sdpa")
        settings.pop("sample_sampler", None)
    else:
        settings["v_parameterization"] = a.get("sdxl_prediction_type") == "v_prediction"
    for k in ("text_encoder_lr", "unet_lr"):
        if k in settings:
            settings[k] = number(settings[k], k)
            if settings[k] < 0:
                raise ValueError(f"{k} 不能为负数")
    opt = c["optimizer_type"]
    optimizer_args = []
    if opt.startswith("DAdapt"):
        settings.update(learning_rate=1.0, unet_lr=1.0, text_encoder_lr=1.0)
        if opt in ("DAdaptation", "DAdaptAdam"):
            optimizer_args = ["decouple=True", "weight_decay=0.01"]
    if opt == "Prodigy":
        optimizer_args = ["decouple=True", "weight_decay=0.01", "use_bias_correction=True",
                          "d_coef=" + str(number(a.get("prodigy_d_coef", "2"), "d_coef"))]
        if a.get("lr_warmup_steps"):
            optimizer_args.append("safeguard_warmup=True")
        if a.get("prodigy_d0"):
            optimizer_args.append("d0=" + str(number(a["prodigy_d0"], "d0")))
    network_args = []
    if not anima and settings["network_module"] == "lycoris.kohya":
        for k in ("conv_dim", "conv_alpha", "dropout", "lycoris_algo", "lokr_factor", "train_norm"):
            if k in settings:
                name = {"lokr_factor": "factor", "lycoris_algo": "algo"}.get(k, k)
                network_args.append(f"{name}={settings.pop(k)}")
    if settings["network_module"] == "networks.dylora":
        network_args.append(f"unit={a.get('dylora_unit', 4)}")
    if a.get("enable_block_weights"):
        for k in ("down_lr_weight", "mid_lr_weight", "up_lr_weight", "block_lr_zero_threshold"):
            if k in settings:
                network_args.append(f"{k}={settings.pop(k)}")
    if a.get("enable_base_weight"):
        scales = [number(s, "base_weights_multiplier") for s in lines(a.get("base_weights_multiplier", ""))]
        if scales:
            if len(scales) != len(lines(a["base_weights"])):
                raise ValueError("基础权重倍率与文件数量不一致")
            settings["base_weights_multiplier"] = scales
    for key, args in (("network_args", network_args), ("optimizer_args", optimizer_args)):
        args.extend(a.get(key + "_custom", []))
        if args:
            settings[key] = args
    for k, v in tomllib.loads(a.get("ui_custom_params", "")).items():
        if k not in CUSTOM or not (type(v) is CUSTOM[k] or CUSTOM[k] is float and type(v) is int):
            raise ValueError(f"不支持的补充参数或类型 {k}，请按字段提示填写")
        if type(v) is float and not math.isfinite(v):
            raise ValueError(f"{k} 请填写有限数值")
        if k == "adaptive_noise_scale" and "noise_offset" not in settings:
            raise ValueError("adaptive_noise_scale 需要同时指定 noise_offset")
        if k == "max_train_steps":
            if v < 1:
                raise ValueError("max_train_steps 必须为正数")
            settings.pop("max_train_epochs")
        if k in ("caption_prefix", "caption_suffix", "caption_separator", "enable_wildcard"):
            subset[k] = v
        else:
            settings[k] = v
    return settings, dataset, subset, a
