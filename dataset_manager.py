"""Inspect owned Kaggle Datasets separately from training input pickers."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import PurePosixPath
import re

import assets
import jobs
from cloud.data_layout import IMAGE_TYPES


def _references():
    models, active = set(), set()
    for job in jobs.list_jobs():
        if job["engine"] == "check" or job.get("rejected"):
            continue
        cfg = job.get("cfg", {})
        weights = {cfg.get(key) for key in ("model_ref", "vae_ref", "qwen3_ref")}
        models.update(weights)
        if job["state"] in jobs.FINAL:
            continue
        active.update(weights)
        active.update((cfg.get("data_ref"), job.get("checkpoint_ref")))
        # Local submissions record the exact environment, kernels and additional inputs.
        metadata = jobs.JOBS / job["ref"].split("/")[1] / "kernel-metadata.json"
        if metadata.is_file():
            active.update(json.loads(metadata.read_text(encoding="utf8"))["dataset_sources"])
    return models, active


def _kind(ref, models):
    slug = ref.split("/")[1]
    if slug.startswith("moss-t4-kernels-"):
        return "T4 编译缓存"
    if slug.startswith(("lora-next-runtime-", "moss-runtime-")):
        return "预编译环境"
    if ref in models or slug.startswith("moss-image-base-"):
        return "模型权重"

    files = {PurePosixPath(f["path"]).name.lower() for f in assets.source_files(ref)}
    if files & {"t4-manifest.json", "t4-kernels.pack"}:
        return "T4 编译缓存"
    if "env-manifest.json" in files or any(name.endswith(".pack") for name in files):
        return "预编译环境"
    if (re.search(r"-ckpt(?:-[a-f0-9]{16})?$", slug)
            and any(re.fullmatch(r"sha256-[a-f0-9]{64}\.txt", name) for name in files)
            and any(name.endswith(".safetensors") for name in files)
            and all(re.fullmatch(r"lora[-_\w.]*\.safetensors|sha256-[a-f0-9]{64}\.txt", name) for name in files)):
        return "中途权重"
    extensions = {PurePosixPath(name).suffix for name in files}
    if extensions & {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx"}:
        return "模型权重"
    if extensions & IMAGE_TYPES:
        return "训练集"
    return "ZIP 压缩包" if ".zip" in extensions else "其他"


def _owned():
    owner = jobs._user()
    return [d for d in assets.list_sources() if d["ref"].startswith(owner + "/")]


def _inspect(item, models, active):
    ref = item["ref"]
    try:
        kind = _kind(ref, models)
    except Exception:
        return dict(item, kind="未核实", high_risk=True, in_use=ref in active,
                    error="无法读取文件清单，请刷新后重试")
    risk = kind in ("模型权重", "预编译环境", "T4 编译缓存") or ref in active
    return dict(item, kind=kind, high_risk=risk, in_use=ref in active, error="")


def list_datasets():
    items = _owned()
    models, active = _references()
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(lambda item: _inspect(item, models, active), items))


def delete(ref, typed_ref):
    from kaggle import api

    item = next((d for d in _owned() if d["ref"] == ref), None)
    if not item:
        raise ValueError("只能删除当前账号拥有的 Dataset，请刷新列表")
    # Recheck on the server even if the page classified it as ordinary earlier.
    current = _inspect(item, *_references())
    if current["error"]:
        raise ValueError(current["error"])
    if current["high_risk"] and typed_ref != ref:
        raise ValueError("高风险 Dataset 需要输入完整标识，刷新后请重新核对")
    owner, slug = ref.split("/")
    if not api.dataset_delete(owner, slug, no_confirm=True):
        raise RuntimeError("Kaggle 未确认删除 Dataset，请刷新列表核对")
