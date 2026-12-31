"""Launch one training job inside the selected Studio image, using its own venv."""
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory


_CLOUD = Path(__file__).resolve().parent


def anima_tail_blocks(cfg, plan):
    """Estimate the number of trailing Anima blocks whose activations fit alongside the batch."""
    settings = plan["settings"]
    if not (settings.get("gradient_checkpointing") and settings.get("cache_latents")
            and settings.get("cache_text_encoder_outputs") and settings.get("mixed_precision") == "bf16"):
        return 0
    if any(settings.get(k) for k in ("blocks_to_swap", "cpu_offload_checkpointing",
                                     "unsloth_offload_checkpointing")):
        return 0

    # PyTorch allocation budgets in GiB, leaving room for the allocator and CUDA.
    budget = {"L4": 17, "A10": 17, "A100-40GB": 30, "L40S": 35}.get(cfg["modal"]["gpu"], 0)
    width = cfg["resolution"]
    load = settings["train_batch_size"] * width * (cfg["height"] or width) / 1024**2
    # L40S at 1024px: batch 4 used 9.62 GiB with full checkpointing, 34.58 with
    # 14 blocks retained. Batch 8 used 14.89 GiB with full checkpointing.
    baseline = 4 + 1.4 * load
    return max(0, min(14, int((budget - baseline) / (0.45 * load))))


def _load(scope, *names):
    # These same fixed snippets run in one shared namespace in training.ipynb.
    for name in names:
        path = _CLOUD / name
        exec(compile(path.read_text("utf8"), str(path), "exec"), scope)


def _run(args, *, repo, env, on_line=None):
    with subprocess.Popen(args, cwd=repo, env=env, text=True, encoding="utf8", errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if on_line:
                    on_line()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, args)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def _anima(scope, folder, stack):
    _load(scope, "prepare.py", "anima_runtime.py", "tensorboard_monitor.py")
    if scope["SETTINGS"]["log_with"] == "tensorboard":
        scope["start_tensorboard"](folder)
        stack.callback(scope["stop_tensorboard"])
    config = scope["prepare_run"](folder)
    tail = anima_tail_blocks(scope["STUDIO_CONFIG"], scope["PLAN"])
    entry = scope["anima_entry"](stack, scope["REPO"], scope["ENTRIES"]["anima"], {},
                                  (_CLOUD / "profile_step.py").read_text("utf8"), modal_tail_blocks=tail)
    scope["run"]([scope["PYTHON"], entry, "--config_file", config])
    final = folder / (scope["OUTPUT_NAME"] + "." + scope["SETTINGS"]["save_model_as"])
    if not final.is_file() or not final.stat().st_size:
        raise RuntimeError("Anima 训练结束后未找到最终 LoRA 权重")
    return final


def _moss(scope, checkpoints, stack):
    _load(scope, "moss_config.py", "moss_train.py")
    base = Path(stack.enter_context(TemporaryDirectory(prefix="studio-moss-")))
    scope["MOSS_RUN"] = scope["prepare_moss"](base, scope["REPO"], checkpoints, scope["PATHS"],
                                              scope["PLAN"], scope["STUDIO_CONFIG"], {})
    scope["train_moss"]()
    return scope["MOSS_RUN"] / "export" / (scope["OUTPUT_NAME"] + "-comfy.safetensors")


def _stop(signum, frame):
    raise SystemExit(128 + signum)


def train(cfg, plan, paths, work, checkpoints):
    """Run in a dedicated process with the image's training repo as its working directory."""
    engine = cfg["engine"]
    if engine not in ("anima", "moss") or cfg["num_gpus"] != 1 or plan["settings"]["mixed_precision"] != "bf16":
        raise ValueError("Modal 训练仅支持单卡 Anima 或 MOSS BF16")
    repo = Path.cwd()
    venv = repo / "extensions/kohya/.venv" if engine == "anima" else repo.parent / "venv"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1", WANDB_MODE="offline",
               ACCELERATE_MIXED_PRECISION="bf16", VIRTUAL_ENV=str(venv),
               PATH=str(venv / "bin") + os.pathsep + os.environ["PATH"])
    for key in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)

    def run(args, on_line=None):
        _run(args, repo=repo, env=env, on_line=on_line)

    # Train on the checkpoint Volume so a killed container cannot lose published steps
    # or optimizer state. Only export the final adapter and reports to the output Volume.
    relative = Path(plan["output"]) / cfg["output_name"]
    folder = checkpoints / relative
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise RuntimeError("检查点目录已存在，无法安全续训，已阻止重复训练") from None
    out = work / relative
    out.mkdir(parents=True, exist_ok=True)
    scope = dict(Path=Path, REPO=repo, PYTHON=str(venv / "bin/python"), ENV=env, RUN_TRAINING=False,
                 STUDIO_CONFIG=dict(cfg, data_ref="", train_data_dir=".", data_zip=False),
                 OUTPUT_NAME=cfg["output_name"], PLAN=plan, SETTINGS=plan["settings"],
                 PATHS=dict(paths), IMAGE_DIR=paths["IMAGE_DIR"], NUM_GPUS=1,
                 REPEATS=cfg["dataset_repeats"], BATCH_SIZE=cfg["train_batch_size"], run=run)
    with ExitStack() as stack:
        previous = signal.signal(signal.SIGTERM, _stop)
        stack.callback(signal.signal, signal.SIGTERM, previous)
        _load(scope, "data_layout.py", "inspect_inputs.py")
        stack.callback(scope["cleanup_training_zip"])
        _load(scope, "config_files.py", "gpu_monitor.py")
        stack.enter_context(scope["gpu_monitor"](1, env))
        final = _anima(scope, folder, stack) if engine == "anima" else _moss(scope, checkpoints, stack)
    target = out / final.relative_to(folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(final, target)
    for name in ("train.toml", "train-sd-scripts.toml", "dataset.toml", "sample-prompts.txt",
                 "metrics.jsonl", "steps-rank0.jsonl"):
        if (folder / name).is_file():
            shutil.copyfile(folder / name, out / name)
    for name in (plan["logs"], "sample"):
        if (folder / name).is_dir():
            shutil.copytree(folder / name, out / name, dirs_exist_ok=True)


if __name__ == "__main__":
    import json
    import sys
    cfg, plan, paths, work, checkpoints = json.load(sys.stdin)
    train(cfg, plan, paths, Path(work), Path(checkpoints))
