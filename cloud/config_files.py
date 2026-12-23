"""Shared by local preview and generated Notebooks. Standard library only."""
import json
from pathlib import PurePosixPath


def toml(values):
    return "".join(f"{k} = {json.dumps(v, ensure_ascii=False, allow_nan=False)}\n" for k, v in values.items())


STUDIO_PREFIX = "# LoRA Studio: "


def studio_comment(cfg, settings):
    # Keep launch settings and UI-only choices invisible to sd-scripts.
    extra = {k: v for k, v in cfg.items() if k not in settings or settings[k] != v}
    return STUDIO_PREFIX + json.dumps(extra, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"


def render_files(plan, paths, output):
    folder = PurePosixPath(str(output).replace("\\", "/"))
    settings = dict(plan["settings"], pretrained_model_name_or_path=paths["MODEL"],
                    output_dir=str(folder), logging_dir=str(folder / plan["logs"]),
                    dataset_config=str(folder / "dataset.toml"))
    for key in ("VAE", "QWEN3", "t5_tokenizer_path", "resume", "llm_adapter_path", "network_weights"):
        if key in paths:
            settings[key.lower()] = paths[key]
    weights = [paths[key] for key in paths if key.startswith("base_")]
    if weights:
        settings["base_weights"] = weights
    if plan["prompt"] or "prompt_file" in paths:
        settings["sample_prompts"] = str(folder / "sample-prompts.txt")
    dataset = "[[datasets]]\n" + toml(plan["dataset"])
    groups = plan.get("groups") or [dict(name=".", repeats=plan["subset"]["num_repeats"])]
    for group in groups:
        directory = paths["IMAGE_DIR"]
        if group["name"] != ".":
            directory = str(PurePosixPath(directory) / group["name"])
        subset = dict(plan["subset"], image_dir=directory, num_repeats=group["repeats"])
        dataset += "\n[[datasets.subsets]]\n" + toml(subset)
    if "reg_data_dir" in paths:
        subset = dict(plan["subset"], image_dir=paths["reg_data_dir"], is_reg=True, num_repeats=1)
        dataset += "\n[[datasets.subsets]]\n" + toml(subset)
    return toml(settings), dataset
