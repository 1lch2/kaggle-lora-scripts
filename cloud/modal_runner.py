"""Run one job in a single-use Modal container. No credentials or training images in job metadata."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from cloud.modal_spec import JOB_ID


def _trainer(engine):
    if engine == "anima":
        repo = Path("/opt/next-26863d6df9e7/lora-scripts-next-26863d6df9e72b37f3abef2b21d619f9bb8a61ed")
        return repo, repo / "extensions/kohya/.venv/bin/python"
    repo = Path("/opt/moss-78416a26f947/KohakuMossTrainer-78416a26f947ea075feb1c4d48db5f069d515c02")
    return repo, repo.parent / "venv/bin/python"


def preflight(engine):
    """Called without GPU overrides only when deploying the training environment."""
    from cloud import modal_train
    repo, python = _trainer(engine)
    files = (["scripts/dev/anima_train_network.py", "vendor/sd-scripts/train_network.py"] if engine == "anima"
             else ["configs/moss/recipes/recipes_lora_24g_bf16.py", "scripts/data/cache_text.py",
                   "scripts/data/cache_latents.py", "scripts/train/moss.py", "../venv/bin/kogine"])
    for path in [repo / file for file in files]:
        if not path.is_file():
            raise FileNotFoundError(path)
    for mount in ("models", "inputs", "outputs", "checkpoints"):
        next(Path("/"+mount).iterdir(), None)
    probe = "import torch; assert not torch.cuda.is_available(); print(torch.__version__)"
    if engine == "anima":
        probe += "; import accelerate, tensorboard, prodigyopt"
    else:
        probe += "; import kohakuengine"
    return subprocess.check_output([python, "-c", probe], cwd=repo, text=True).strip()


def _safe_path(root, name):
    if not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("无效的任务路径")
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("挂载路径超出任务目录")
    return path


def _launch(cfg, plan, sources, work, checkpoints):
    # The container's base interpreter hosts the worker, not PyTorch.
    repo, python = _trainer(cfg["engine"])
    probe = """
import torch
if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported():
    raise RuntimeError("训练需要一张原生支持 BF16 的 GPU")
print(torch.cuda.get_device_name(), torch.__version__, 'BF16', flush=True)
"""
    with (work / "train.log").open("a", encoding="utf8") as log:
        subprocess.run([python, "-c", probe], check=True, stdout=log, stderr=subprocess.STDOUT)
    with TemporaryDirectory(prefix="studio-data-") as tmp:
        paths = {key: str(_safe_path(Path("/models"), cfg[field]))
                 for key, field in (("MODEL", "pretrained_model_name_or_path"), ("QWEN3", "qwen3"), ("VAE", "vae"))}
        local = Path(tmp) / "images"
        if cfg["data_zip"]:
            local = _safe_path(sources, cfg["train_data_dir"])
        else:
            shutil.copytree(sources, local)
        paths["IMAGE_DIR"] = str(local)
        # Send the already validated plan to a separate process so native trainer output is captured.
        cmd = ["/usr/local/bin/python", "-u", Path(__file__).with_name("modal_train.py")]
        with subprocess.Popen(cmd, cwd=repo, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace") as proc:
            try:
                json.dump([cfg, plan, paths, str(work), str(checkpoints)], proc.stdin)
                proc.stdin.close()
                pending = []
                last = time.monotonic()
                for line in proc.stdout:
                    pending.append(line)
                    if time.monotonic() - last < 3 and len(pending) < 1024:
                        continue
                    # Closing each batch makes it visible to Volume readers.
                    with (work / "train.log").open("a", encoding="utf8") as log:
                        log.writelines(pending)
                    pending.clear()
                    last = time.monotonic()
                if pending:
                    with (work / "train.log").open("a", encoding="utf8") as log:
                        log.writelines(pending)
                if proc.wait():
                    raise RuntimeError(f"训练进程退出码 {proc.returncode}，请查看训练日志")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()


def execute(engine, job_id, cfg, plan, call_id, inputs, outputs, checkpoints, root=Path("/")):
    match = JOB_ID.fullmatch(job_id)
    if not match or match[1] != engine or cfg["engine"] != engine or cfg["provider"] != "modal":
        raise ValueError("任务与训练入口不匹配")
    sources = root / "inputs" / job_id
    work = root / "outputs" / job_id
    saved = root / "checkpoints" / job_id
    work.mkdir(parents=True, exist_ok=True)
    status = work / "status.json"

    def report(state, detail=""):
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(state=state, detail=detail, call_id=call_id), ensure_ascii=False), "utf8")
        tmp.replace(status)
        outputs.commit()

    if status.exists():
        previous = json.loads(status.read_text("utf8"))
        if previous.get("call_id") != call_id:
            raise ValueError("已有其他任务使用该目录")
        if previous["state"] == "COMPLETE":
            return
        # Modal may replay a preempted input even with retries=0. Never charge for a second full run.
        report("ERROR", "容器中断，已阻止从头重复训练。请检查已保存的检查点。")
        raise RuntimeError("训练已中断")
    report("RUNNING")
    try:
        saved.mkdir(parents=True, exist_ok=True)
        _safe_path(saved, plan["output"])
        _safe_path(saved, plan["logs"])
        _safe_path(saved, cfg["output_name"])
        try:
            _launch(cfg, plan, sources, work, saved)
        finally:
            checkpoints.commit()
    except Exception as exc:
        with (work / "train.log").open("a", encoding="utf8") as log:
            log.write(f"\n{type(exc).__name__}: {exc}\n")
        report("ERROR", f"训练失败（{type(exc).__name__}），请查看日志")
        raise
    else:
        report("COMPLETE")
    finally:
        try:
            if sources.exists():
                shutil.rmtree(sources)
                inputs.commit()
        except OSError:
            # The desktop sync also retries per-job input cleanup after termination.
            print("临时训练集将在任务同步时清理", flush=True)
