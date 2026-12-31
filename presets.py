"""Flat training TOML with optional Studio launch metadata in a comment."""
import json
import tomllib
from pathlib import PurePosixPath

import jobs
import training
from cloud.config_files import STUDIO_PREFIX, studio_comment, toml

_INPUTS = {"pretrained_model_name_or_path": ("MODEL", "model_ref"), "vae": ("VAE", "vae_ref"),
           "qwen3": ("QWEN3", "qwen3_ref"), "train_data_dir": ("IMAGE_DIR", "data_ref")}
_MOUNT = "/kaggle/input/datasets/"


def _flat(c):
    plan = jobs._plan(c)
    fields = dict(plan["settings"])
    fields.update({k: v for k, v in plan["dataset"].items() if k in training.DATA})
    fields.update({k: v for k, v in plan["subset"].items() if k != "num_repeats"})
    fields.update(resolution=str(c["resolution"]) + (f",{c['height']}" if c["height"] else ""),
                  dataset_repeats=c["dataset_repeats"], output_dir=plan["output"], logging_dir=plan["logs"])
    if c.get("provider") == "modal":
        paths = {k: "/models/" + path if ref else path for k, (ref, path) in jobs._inputs(c).items()
                 if path and k != "IMAGE_DIR"}
    else:
        paths = {k: str(PurePosixPath(_MOUNT, ref, path)) if ref else path
                 for k, (ref, path) in jobs._inputs(c).items() if path}
    for key, (source, _) in _INPUTS.items():
        if source in paths:
            fields[key] = paths[source]
    for key in training.PATHS & paths.keys():
        fields["sample_prompts" if key == "prompt_file" else key] = paths[key]
    weights = [path for k, path in paths.items() if k.startswith("base_")]
    if weights:
        fields["base_weights"] = weights
    return fields


def _clear_local_selection(c):
    if c.get("provider") == "modal":
        c.update(data_ref="", train_data_dir=".", data_zip=False, data_groups=[])


def dumps(cfg):
    c = jobs.normalize(cfg)
    _clear_local_selection(c)
    fields = _flat(c)
    return toml(fields) + studio_comment(c, fields)


def _load_path(c, key, path):
    _, ref = _INPUTS[key]
    if not isinstance(path, str):
        raise ValueError(f"{key} 应为路径")
    if c.get("provider") == "modal" and path.startswith("/models/") and key != "train_data_dir":
        if not (key in ("vae", "qwen3") and not c.get(ref) and c.get("model_ref")):
            c[ref] = "lora-models"
        c[key] = path.removeprefix("/models/")
    elif path.startswith(_MOUNT):
        owner, rel = training.path_parts(path)
        if not (key in ("vae", "qwen3") and not c.get(ref) and owner == c.get("model_ref")):
            c[ref] = owner
        c[key] = rel
    elif path.startswith("/") or "\\" in path or ":" in path:
        # Local filesystem paths cannot be mounted in a Kaggle session.
        c[ref], c[key] = "", "." if key == "train_data_dir" else ""
    else:
        c[key] = path


def _args(c, key, args):
    if not isinstance(args, list) or not all(isinstance(arg, str) and "=" in arg for arg in args):
        raise ValueError(f"{key} 应为 key=value 字符串数组")
    a = c["advanced"]
    if key == "optimizer_args" and c["optimizer_type"] == "Prodigy":
        for arg in args:
            name, value = arg.split("=", 1)
            if name in ("d_coef", "d0"):
                a["prodigy_" + name] = value
    custom = key + "_custom"
    a.pop(custom, None)
    # The compiler already injects optimizer/adapter defaults.
    generated = jobs._settings(c).get(key, [])
    a[custom] = [arg for arg in args if arg not in generated]


def loads(text):
    text = text.lstrip("\ufeff")
    raw = tomllib.loads(text)
    comment = next((line for line in text.splitlines() if line.startswith(STUDIO_PREFIX)), None)
    if not comment and ("advanced" in raw or "engine" in raw or raw.keys() & jobs.ALIASES.keys()):
        _clear_local_selection(raw)
        return jobs.normalize(raw)
    # sd-scripts also accepts one level of section headings.
    fields = {}
    for key, value in raw.items():
        section = value if isinstance(value, dict) else {key: value}
        if fields.keys() & section.keys():
            raise ValueError("TOML 分组中存在重复参数")
        fields.update(section)
    meta = jobs.migrate_config(json.loads(comment[len(STUDIO_PREFIX):])) if comment else {}
    modal_path = (not comment and fields.get("mixed_precision") == "bf16"
                  and str(fields.get("pretrained_model_name_or_path", "")).startswith("/models/"))
    c = jobs.defaults(meta.get("provider", "modal" if modal_path else "kaggle"))
    if comment:
        c.update(meta)
    elif fields.get("model_train_type") == "moss-lora":
        c.update(jobs.moss_defaults(c.get("provider")), engine="moss")
    elif "qwen3" not in fields and fields.get("network_module") in ("networks.lora", "networks.dylora", "networks.oft"):
        c["engine"] = "sdxl"
    for key in (set(training.BASIC) - {"resolution"}) | {"output_name", "dataset_repeats"}:
        if key in fields:
            value = fields.pop(key)
            if key == "network_alpha" and isinstance(value, float) and value.is_integer():
                value = int(value)
            c[key] = value
    if "resolution" in fields:
        size = fields.pop("resolution")
        parts = size if isinstance(size, list) else str(size).split(",")
        if len(parts) not in (1, 2) or not all(str(x).strip().isdigit() for x in parts):
            raise ValueError("resolution 应为宽度或宽度,高度")
        c.update(resolution=int(parts[0]), height=int(parts[1]) if len(parts) == 2 else 0)
    runtime = bool(comment and "dataset_config" in fields)
    for key in _INPUTS:
        if key in fields:
            path = fields.pop(key)
            if not runtime or str(path).startswith((_MOUNT, "/models/")):
                _load_path(c, key, path)
    _clear_local_selection(c)
    if comment or c["engine"] == "moss":
        # Preserve inactive UI branches and generated arguments. Explicit TOML edits win.
        c = jobs.normalize(c)
        original = _flat(c)
        fields = {k: v for k, v in fields.items() if original.get(k) != v}
    a = c["advanced"]
    allowed = {f["key"]: f for f in training.fields(c["engine"], c.get("provider"))
               if not any(f.get(k) for k in ("hidden", "disabled", "managed"))}
    fields.pop("dataset_config", None)
    if c["engine"] == "anima":
        if fields.get("attn_mode") == "sdpa":
            fields["attn_mode"] = ""
        module = fields.pop("network_module", None)
        if module and "lora_type" not in fields and not comment:
            a["lora_type"] = {"networks.lora_anima": "lora", "networks.tlora_anima": "tlora",
                              "networks.loha": "loha", "lycoris.kohya": "lokr"}.get(module, "")
    elif "v_parameterization" in fields:
        a["sdxl_prediction_type"] = "v_prediction" if fields.pop("v_parameterization") else "eps"
    for key in ("logging_dir", "output_dir"):
        if runtime:
            fields.pop(key, None)
        elif key in fields and str(fields[key]).startswith("/kaggle/working/"):
            path = fields.pop(key)
            directory = PurePosixPath(path)
            relative = directory.parent.relative_to("/kaggle/working") if key == "output_dir" else directory.name
            if str(relative) != ".":
                a[key] = str(relative)
    if "sample_prompts" in fields:
        path = fields.pop("sample_prompts")
        if isinstance(path, str) and path.startswith(_MOUNT):
            a.update(enable_preview=True, prompt_file=path)
    if "base_weights" in fields:
        if not isinstance(fields["base_weights"], list) or not all(isinstance(x, str) for x in fields["base_weights"]):
            raise ValueError("base_weights 应为路径数组")
        a.update(enable_base_weight=True, base_weights="\n".join(fields.pop("base_weights")))
    if "base_weights_multiplier" in fields:
        if not isinstance(fields["base_weights_multiplier"], list):
            raise ValueError("base_weights_multiplier 应为倍率数组")
        a["base_weights_multiplier"] = "\n".join(map(str, fields.pop("base_weights_multiplier")))
    custom = {}
    for key in list(fields):
        if key in allowed:
            value = fields.pop(key)
            if key in ("unet_lr", "text_encoder_lr"):
                value = str(value)
            a[key] = value
        elif key in training.CUSTOM:
            custom[key] = fields.pop(key)
    if custom:
        a["ui_custom_params"] = toml(tomllib.loads(a.get("ui_custom_params", "")) | custom)
    for key in ("optimizer_args", "network_args"):
        if key in fields:
            _args(c, key, fields.pop(key))
    if fields:
        raise ValueError("未识别的训练参数：" + ", ".join(sorted(fields)))
    return jobs.normalize(c)
