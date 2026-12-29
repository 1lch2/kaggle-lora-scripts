"""Generate a separate private one-epoch benchmark. This command never submits it."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

import nbformat

import jobs
import job_sync
from .patch_runtime import replace_once

HERE = Path(__file__).parent
# kohya-ss/sd-scripts v0.13.1, library/qwen_image_autoencoder_kl_2d.py (LF).
VAE_HASH = "c910e199e3b0c73becbf160d5667fab8ef7b07f42d6632bcf3597ca44aaacc2c"


def source_config(ref):
    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = ref.split("/")
    request.version_label = "v1"
    if request.user_name != jobs._user():
        raise ValueError("训练任务与当前账号不一致")
    with api.build_kaggle_client() as client:
        original = client.kernels.kernels_api_client.get_kernel(request)
    if not original.metadata.is_private or original.metadata.ref != ref:
        raise ValueError("原任务账号或可见性不匹配")
    return job_sync._parameters(original.blob.source)


def one_epoch(source):
    cfg = jobs.normalize(deepcopy(source["STUDIO_CONFIG"]))
    if jobs._plan(cfg) != source["PLAN"] or jobs._inputs(cfg) != source["INPUTS"]:
        raise ValueError("训练参数或挂载和原 Notebook 不一致")
    cfg["max_train_epochs"] = 1
    cfg["checkpoint_sync"] = False
    cfg["advanced"].update(save_every_n_epochs="", save_state=False)
    cfg = jobs.normalize(cfg)
    s = jobs._plan(cfg)["settings"]
    if (cfg["engine"] != "anima" or not cfg["use_pack"] or not s["gradient_checkpointing"]
            or s.get("gradient_accumulation_steps", 1) != 1 or s.get("max_train_steps")
            or s.get("save_every_n_steps") or s.get("save_state_on_train_end") or s.get("resume")):
        raise ValueError("实验仅用于环境包内 Anima 单轮训练，须开启梯度检查点、累积 1 且无额外步数或存盘计划")
    return cfg


def customize(nb, vae_path):
    vae = vae_path.read_text("utf8")
    if hashlib.sha256(vae.encode()).hexdigest() != VAE_HASH:
        raise ValueError("2D VAE 源码与 sd-scripts v0.13.1 不符")
    cells = {cell.id: cell for cell in nb.cells}
    cells["overview"].source = "# Anima T4 · 单轮性能实验\n仅输出逐步数据、配置和日志，不保存模型。"
    stage = (HERE / "stage.py").read_text("utf8") + """
t4_started = time.monotonic()
t4_pool = ThreadPoolExecutor(1)
t4_weights = t4_pool.submit(stage_weights, PATHS)
"""
    nb.cells.insert(nb.cells.index(cells["provision"]), nbformat.v4.new_code_cell(stage, id="t4-stage"))
    profile = (HERE / "profile_step.py").read_text("utf8")
    patch = (HERE / "patch_runtime.py").read_text("utf8") + f"""
try:
    PATHS.update(t4_weights.result())
finally:
    t4_pool.shutdown()
print(f"T4_READY weights+environment {{time.monotonic() - t4_started:.2f}}s")
install_experiment(REPO / "vendor/sd-scripts", {profile!r}, {vae!r})
"""
    nb.cells.insert(nb.cells.index(cells["preflight"]), nbformat.v4.new_code_cell(patch, id="t4-runtime"))
    train = cells["train"]
    before, marker, rest = train.source.partition("        weights = sorted(folder.glob(")
    if not marker:
        raise ValueError("未找到训练模板的输出检查")
    train.source = (jobs.ROOT / "cloud/gpu_monitor.py").read_text("utf8") + "\n" + replace_once(
        before, "        with checkpoint_monitor(folder, OUTPUT_NAME, SETTINGS['save_model_as'], publish, timeout=180):",
        "        with gpu_monitor(NUM_GPUS, ENV):")
    train.source += """        for rank in range(NUM_GPUS):
            rows = [json.loads(line) for line in (folder / f"steps-rank{rank}.jsonl").read_text().splitlines()]
            if not rows or [row["step"] for row in rows] != list(range(1, len(rows) + 1)):
                raise RuntimeError(f"GPU {rank} 步数不连续")
            print("T4_DONE", rank, len(rows), "skipped", sum(r["skipped"] for r in rows))
""" + "    finally:\n" + rest.split("    finally:\n", 1)[1]
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_ref")
    parser.add_argument("slug")
    parser.add_argument("--vae", type=Path, default=Path(".cache/upstream/qwen_image_autoencoder_kl_2d.py"))
    args = parser.parse_args()
    if not re.fullmatch(r"anima-t4-perf-[a-z0-9-]{1,35}", args.slug):
        parser.error("请使用独立的 anima-t4-perf- 前缀")
    cfg = one_epoch(source_config(args.source_ref))
    count = jobs._check_sources(cfg)
    nb, meta = jobs._generate(cfg, jobs._user() + "/" + args.slug, count=count, timeout_seconds=2700)
    customize(nb, args.vae)
    folder = jobs.ROOT / ".cache" / args.slug
    folder.mkdir(parents=True)
    nbformat.write(nb, folder / meta["code_file"])
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(folder, count, meta["dataset_sources"])


if __name__ == "__main__":
    main()
