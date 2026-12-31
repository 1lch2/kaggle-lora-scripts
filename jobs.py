"""Create private, versioned Kaggle jobs from the checked-in notebook template."""
from collections import deque
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
from pathlib import Path, PurePosixPath
import re
import secrets
from threading import Lock, Thread
from tempfile import TemporaryDirectory

import nbformat
import training
from cloud.config_files import render_files
from cloud.checkpoint_publish import checkpoint_dataset, checkpoint_sha256
from cloud.data_layout import repeat_prefix, training_choices
from cloud.modal_train import anima_tail_blocks
from requests import HTTPError


ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "notebook"
JOBS = ROOT / ".local/jobs"
OUTPUT = ROOT / "output"
FINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
_submitting = Lock()
_saving = Lock()
ALIASES = dict(rank="network_dim", alpha="network_alpha", epochs="max_train_epochs",
               batch_size="train_batch_size", optimizer="optimizer_type", scheduler="lr_scheduler",
               model="pretrained_model_name_or_path", image_dir="train_data_dir", repeats="dataset_repeats")


MODAL_GPUS = ("L4", "A10", "L40S", "A100-40GB")


def defaults(provider="kaggle"):
    cfg = dict(engine="anima", model_ref="", pretrained_model_name_or_path="", vae_ref="", vae="",
                qwen3_ref="", qwen3="", data_ref="", train_data_dir=".", output_name="my_lora",
                resolution=768, dataset_repeats=1, max_train_epochs=5, network_dim=16, network_alpha=16,
                learning_rate=1e-4, train_batch_size=1, optimizer_type="AdamW", lr_scheduler="constant", seed=42,
                use_pack=False, timeout_minutes=120, num_gpus=2, height=0, internet=False, advanced={},
                data_groups=[], data_zip=False, checkpoint_sync=True)
    if provider == "modal":
        cfg.update(provider="modal", modal=dict(gpu="L4", cpu=2, memory_gib=16),
                   resolution=1024, train_batch_size=8, num_gpus=1, checkpoint_sync=False)
    elif provider != "kaggle":
        raise ValueError("不支持的算力提供商")
    return cfg


def moss_defaults(provider):
    if provider == "modal":
        base = defaults(provider)
        return dict(training.MOSS_DEFAULTS, modal=base["modal"], train_batch_size=base["train_batch_size"])
    return training.MOSS_DEFAULTS


def migrate_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("训练配置必须为对象")
    result = cfg.copy()
    for old, key in ALIASES.items():
        if old in result:
            if key in result and result[key] != result[old]:
                raise ValueError(f"训练参数冲突：{old} 与 {key}")
            result[key] = result.pop(old)
    return result


def _check_modal(c):
    resources = c["modal"]
    if (not isinstance(resources, dict) or resources.keys() != {"gpu", "cpu", "memory_gib"}
            or resources["gpu"] not in MODAL_GPUS):
        raise ValueError("请检查 Modal GPU、CPU 和内存设置")
    for k, lo, hi in (("cpu", 1, 8), ("memory_gib", 8, 128)):
        if type(resources[k]) is not int or not lo <= resources[k] <= hi:
            raise ValueError(f"Modal {k} 需要 {lo}–{hi} 的整数")
    if c["use_pack"] or c["internet"] or c["checkpoint_sync"]:
        raise ValueError("Modal 使用训练镜像和独立检查点卷，请清除 Kaggle 运行选项")
    for k in ("model_ref", "qwen3_ref", "vae_ref"):
        if c[k] and c[k] != "lora-models":
            raise ValueError("Modal 模型请从 lora-models 选择")
    if c["qwen3"] and not c["qwen3"].lower().endswith(".safetensors"):
        raise ValueError("请选择 .safetensors 文本编码器")
    if c["data_ref"] and not re.fullmatch(r"local/[\w-]+", c["data_ref"], re.ASCII):
        raise ValueError("请重新选择本机训练集")
    if c["data_groups"] or "/" in c["train_data_dir"] or (not c["data_zip"] and c["train_data_dir"] != "."):
        raise ValueError("Modal 请选择本机训练文件夹或 ZIP")


def normalize(cfg):
    cfg = migrate_config(cfg)
    provider = cfg.get("provider", "kaggle")
    modal = provider == "modal"
    base = defaults(provider)
    if not modal:
        cfg.pop("provider", None)
    if cfg.get("engine") == "moss":
        base.update(moss_defaults(provider))
    if cfg.keys() - base.keys():
        raise ValueError("未识别的训练参数：" + ", ".join(sorted(cfg.keys() - base.keys())))
    c = base | cfg
    for key, value in base.items():
        if isinstance(value, str):
            if not isinstance(c[key], str) or any(not ch.isprintable() for ch in c[key]):
                raise ValueError(f"{key} 需要可打印文本")
            c[key] = c[key].strip()
    if c["engine"] not in training.schemas_for(provider):
        raise ValueError("不支持的训练引擎")
    if any(type(c[k]) is not bool for k in ("use_pack", "internet", "checkpoint_sync")):
        raise ValueError("环境来源和网络选项必须是布尔值")
    if not re.fullmatch(r"[\w-]{1,64}", c["output_name"]):
        raise ValueError("输出名限 1–64 个字母、数字、汉字、短横线或下划线")
    bounds = {"resolution": (256, 2048), "dataset_repeats": (1, 1000), "max_train_epochs": (1, 1000),
              "network_dim": (1, 512), "network_alpha": (1, 512), "train_batch_size": (1, 32),
              "num_gpus": (1, 1 if modal else 2), "height": (0, 2048),
              "timeout_minutes": (1, 1440 if modal else 720), "seed": (0, 2**32 - 1)}
    for key, (lo, hi) in bounds.items():
        if type(c[key]) is not int or not lo <= c[key] <= hi:
            raise ValueError(f"{key} 需要 {lo}–{hi} 的整数")
    if c["resolution"] % 64 or c["height"] % 64 or 0 < c["height"] < 256:
        raise ValueError("分辨率须为 64 的倍数")
    if type(c["learning_rate"]) not in (float, int) or not 0 < c["learning_rate"] <= 1:
        raise ValueError("学习率须大于 0 且不超过 1")
    c["learning_rate"] = float(c["learning_rate"])
    c["train_data_dir"] = c["train_data_dir"] or "."
    if type(c["data_zip"]) is not bool or not isinstance(c["data_groups"], list):
        raise ValueError("训练目录配置无效")
    if c["data_zip"] and (not c["train_data_dir"].lower().endswith(".zip") or c["data_groups"]):
        raise ValueError("请重新选择 ZIP 文件")
    if modal:
        _check_modal(c)
    else:
        for key in ("model_ref", "vae_ref", "qwen3_ref", "data_ref"):
            if c[key] and not re.fullmatch(r"[\w-]+/[\w-]+", c[key], re.ASCII):
                raise ValueError(f"{key} 应为 owner/slug")
    seen = set()
    for g in c["data_groups"]:
        if (not isinstance(g, dict) or set(g) != {"name", "count", "repeats"}
                or not isinstance(g["name"], str) or not g["name"].isprintable()
                or any(ch in g["name"] for ch in "/\\:") or g["name"] in seen
                or type(g["count"]) is not int or g["count"] < 1
                or type(g["repeats"]) is not int or repeat_prefix(g["name"]) != g["repeats"]):
            raise ValueError("训练子目录或重复次数无效，请重新选择数据集")
        seen.add(g["name"])
    for key in ("pretrained_model_name_or_path", "vae", "qwen3", "train_data_dir"):
        value = c[key]
        if not value or value == "." and key in ("train_data_dir", "qwen3"):
            continue
        if ":" in value or "\\" in value or any(p in ("", ".", "..") for p in value.split("/")):
            raise ValueError(f"{key} 应为数据集内的相对路径")
        if key in ("pretrained_model_name_or_path", "vae") and not value.lower().endswith(".safetensors"):
            raise ValueError(f"{key} 应为 .safetensors 文件")
    if c["engine"] == "sdxl":
        c["qwen3"] = c["qwen3_ref"] = ""
    training.active(c)
    return c


def _inputs(c):
    refs = {"IMAGE_DIR": (c["data_ref"], c["train_data_dir"]),
            "MODEL": (c["model_ref"], c["pretrained_model_name_or_path"])}
    if c["vae"] or c["engine"] in ("anima", "moss"):
        refs["VAE"] = (c["vae_ref"] or c["model_ref"], c["vae"])
    if c["engine"] in ("anima", "moss"):
        refs["QWEN3"] = (c["qwen3_ref"] or c["model_ref"], c["qwen3"])
    refs.update(training.extra_inputs(training.active(c)))
    return refs


def _settings(c):
    return training.compile_options(c)[0]


def _plan(c):
    settings, dataset, subset, a = training.compile_options(c)
    return dict(settings=settings, dataset=dataset, subset=subset, logs=a["logging_dir"], output=a["output_dir"],
                groups=c["data_groups"], archive=c["data_zip"],
                stage=bool(a.get("cache_latents_to_disk") or a.get("cache_text_encoder_outputs_to_disk")
                           or a.get("prefer_json_caption")),
                json_labels=a.get("prefer_json_caption", False), random_prompt=a.get("randomly_choice_prompt", False),
                prompt=training.prompt(a, c["engine"] == "anima"))


def _internet(c):
    # SDXL loads CLIP tokenizers not present in the runtime archive.
    return not c["use_pack"] or c["engine"] == "sdxl" or c["internet"] or c["checkpoint_sync"]


def preview(cfg):
    c = normalize(cfg)
    plan = _plan(c)
    modal = c.get("provider") == "modal"
    missing = []
    paths = {}
    for key, (ref, path) in _inputs(c).items():
        if not ref or not path:
            missing.append({"IMAGE_DIR": "训练集", "MODEL": "底模", "VAE": "VAE",
                            "QWEN3": "Qwen3.5" if c["engine"] == "moss" else "Qwen3"}[key])
            paths[key] = "<待选择>"
        elif modal:
            paths[key] = "/tmp/images" if key == "IMAGE_DIR" else "/models/" + path
        else:
            paths[key] = str(PurePosixPath("/kaggle/input/datasets", ref, path))
    folder = (f"/checkpoints/<本次任务>/{plan['output']}/{c['output_name']}" if modal
              else f"/kaggle/working/{plan['output']}/<本次任务>")
    train, dataset = render_files(plan, paths, folder)
    if c["data_zip"]:
        dataset = dataset.partition("[[datasets.subsets]]")[0] + "\n# ZIP 在云端解压后，按各图片目录生成 subsets 并读取目录重复次数。"
    settings = plan["settings"]
    duration = f"{settings['max_train_steps']} 步" if "max_train_steps" in settings else f"{c['max_train_epochs']} 轮"
    gpu = c["modal"]["gpu"] + " × 1 · BF16" if modal else f"T4 × {c['num_gpus']}"
    sources = ["lora-models", "lora-inputs"] if modal else sorted({r for r, _ in _inputs(c).values() if r})
    result = dict(cfg=c, missing=missing, toml=train, dataset_toml=dataset, prompt=plan["prompt"],
                  internet=True if modal else _internet(c), stage=plan["stage"], sources=sources,
                  summary=f"{c['engine'].upper()} · {gpu} · {c['resolution']}×{c['height'] or c['resolution']} · "
                          f"Rank {c['network_dim']} · {duration} · 最长 {c['timeout_minutes']} 分钟")
    if modal and c["engine"] == "anima":
        result["anima_tail_blocks"] = anima_tail_blocks(c, plan)
    return result


def _check_sources(c):
    from assets import source_files
    inventory = {}
    a = training.active(c)
    ext = a["caption_extension"]
    count = 0
    for key, (ref, path) in _inputs(c).items():
        if ref not in inventory:
            inventory[ref] = {PurePosixPath(row["path"]) for row in source_files(ref)}
        files = inventory[ref]
        target = PurePosixPath(path)
        if key == "IMAGE_DIR" and c["data_zip"]:
            if target not in files:
                raise ValueError("找不到所选 ZIP，请刷新数据集")
            continue
        if key == "IMAGE_DIR" and c["data_groups"]:
            choices = training_choices(files, ext, a.get("prefer_json_caption"))
            grouped = next((i for i in choices if i.get("groups") and i["path"] == path), None)
            if not grouped or grouped["groups"] != c["data_groups"]:
                raise ValueError("训练子目录或图片数量已变化，请重新选择训练集")
            if grouped["missing"]:
                raise ValueError(f"训练子目录中有 {grouped['missing']} 张图片缺少标签")
            count = grouped["count"]
            continue
        if key in ("IMAGE_DIR", "reg_data_dir"):
            images = [f for f in files if f.parent == target and
                      f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}]
            if not images:
                raise ValueError(f"{ref}/{path} 下没有图片，请选择直接包含图片的目录")
            if key == "reg_data_dir":
                continue
            missing = [f.name for f in images if f.with_suffix(ext) not in files
                       and not (a.get("prefer_json_caption") and f.with_suffix(".json") in files)]
            if missing:
                raise ValueError(f"{len(missing)} 张图缺少同名 {ext}，如 {missing[0]}")
            count = len(images)
        elif key == "QWEN3" and not path.lower().endswith(".safetensors"):
            if target / "config.json" not in files or not any(
                    f.parent == target and f.suffix == ".safetensors" for f in files):
                raise ValueError("请选择 Qwen3 权重或包含 config.json 和权重的目录")
        elif key in ("resume", "t5_tokenizer_path"):
            if not any(p.parent == target for p in files):
                raise ValueError(f"未找到目录 {ref}/{path}")
        elif target not in files:
            raise ValueError(f"未找到 {ref}/{path}")
    return count


_RESOLVE = '''
from pathlib import Path

def mount(ref, rel):
    slug = ref.split("/")[1]
    base = Path("/kaggle/input")
    # Kaggle supports both owner-scoped and legacy flat mount layouts.
    roots = [base / "datasets" / ref, base / ref]
    if all(src == ref or not src.endswith("/" + slug) for src, _ in INPUTS.values()):
        roots.append(base / slug)
    for root in roots:
        if root.is_dir():
            return str(root / rel)
    raise FileNotFoundError(f"未找到已挂载数据集 {ref}")

PATHS = {k: mount(*pair) for k, pair in INPUTS.items()}
IMAGE_DIR = PATHS["IMAGE_DIR"]
MODEL = PATHS["MODEL"]
VAE = PATHS.get("VAE", "")
QWEN3 = PATHS.get("QWEN3", "")
'''


def _checkpoint_ref(c, ref):
    return ref + "-ckpt" if c["checkpoint_sync"] else None


def _generate(c, ref, *, count=None, timeout_seconds=None):
    nb = nbformat.read(ROOT / "cloud/training.ipynb", as_version=4)
    cells = {cell.id: cell for cell in nb.cells}
    inputs = _inputs(c)
    values = dict(ENGINE=c["engine"], OUTPUT_NAME=c["output_name"], RESOLUTION=c["resolution"],
                  REPEATS=c["dataset_repeats"], EPOCHS=c["max_train_epochs"], RANK=c["network_dim"],
                  LEARNING_RATE=c["learning_rate"], BATCH_SIZE=c["train_batch_size"])
    plan = _plan(c)
    values.update(RUN_TRAINING=True, NUM_GPUS=c["num_gpus"], INPUTS=inputs, PLAN=plan,
                  CHECKPOINT_REF=_checkpoint_ref(c, ref), STUDIO_CONFIG=c, STUDIO_COUNT=count,
                  STUDIO_TIMEOUT_SECONDS=timeout_seconds)
    cells["parameters"].source = "".join(f"{k} = {v!r}\n" for k, v in values.items()) + "SETTINGS = PLAN['settings']\n" + _RESOLVE
    trainer = "KohakuMossTrainer" if c["engine"] == "moss" else "LoRA Scripts Next"
    cells["overview"].source = (
        f"# {trainer} · 私密训练任务\n\n由本地工作台生成。重新运行会使用 GPU 配额并启动训练。")
    cloud = ROOT / "cloud"

    def snippets(*files):
        return "\n".join((cloud / file).read_text(encoding="utf8") for file in files)

    cells["inspect"].source = snippets("data_layout.py", "inspect_inputs.py")
    if c["engine"] == "moss":
        cells["provision"].source = snippets("moss_install.py")
        cells["preflight"].source = snippets("config_files.py", "moss_config.py") + (
            "\nMOSS_RUN = prepare_moss(BASE, REPO, WORK, PATHS, PLAN, STUDIO_CONFIG, staged_weights)\n")
        cells["train"].source = snippets("gpu_monitor.py", "moss_train.py")
    else:
        prepare = snippets("config_files.py", "prepare.py", "checkpoint_monitor.py",
                           "checkpoint_publish.py", "gpu_monitor.py")
        if c["engine"] == "anima":
            prepare += "\n" + snippets("anima_runtime.py")
            profile = snippets("profile_step.py")
            prepare += f"\nSTEP_PROFILE = {profile!r}\n"
        cells["train"].source = prepare + "\n" + cells["train"].source
        nb.cells.insert(nb.cells.index(cells["train"]), nbformat.v4.new_code_cell(
            snippets("tensorboard_monitor.py"), id="tensorboard"))
    slug = ref.split("/")[1]
    meta = dict(id=ref, title=slug.replace("-", " "), language="python", kernel_type="notebook",
                code_file="train.ipynb", is_private=True, enable_gpu=True, enable_tpu=False,
                enable_internet=_internet(c), dataset_sources=sorted({r for r, _ in inputs.values() if r}),
                kernel_sources=[], competition_sources=[], model_sources=[])
    if c["use_pack"]:
        if c["engine"] == "moss":
            import moss_pack as runtime
        else:
            import env_pack as runtime
        if not runtime.status()["ready"]:
            raise ValueError("环境包尚未就绪，请等待完成或改用在线安装")
        runtime.attach(nb, meta)
    if c["engine"] in ("anima", "moss"):
        provision = cells["provision"]
        provision.source = (snippets("weight_stage.py") +
                            "\nweight_stage = start_weight_stage(PATHS) if RUN_TRAINING else None\n" +
                            provision.source)
        if c["engine"] == "moss":
            provision.source += "\nstaged_weights = weight_stage.result() if weight_stage else {}\n"
    if plan["settings"].get("log_with") == "wandb":
        cells["provision"].source += '\nENV.pop("WANDB_DISABLED", None)\nENV["WANDB_MODE"] = "offline"'
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    return nb, meta


def _user():
    from kaggle import api
    user = api.get_config_value("username")
    if not user or not re.fullmatch(r"[\w-]+", user, re.ASCII):
        raise ValueError("请先点击左下角头像登录 Kaggle")
    return user


def _save(job):
    slug = job["ref"].split("/")[1]
    folder = JOBS / slug
    folder.mkdir(exist_ok=True, parents=True)
    with _saving:
        # A status request started before reconciliation must not recreate a removed run.
        if (folder / "job.archived.json").exists():
            return
        draft = folder / "job.tmp"
        draft.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        draft.replace(folder / "job.json")


def _archive_job(ref, *, restore=False):
    folder = JOBS / ref.split("/")[1]
    source, target = folder / "job.json", folder / "job.archived.json"
    if restore:
        source, target = target, source
    with _saving:
        if not source.is_file() or target.exists():
            return False
        if json.loads(source.read_text(encoding="utf-8"))["ref"] != ref:
            return False
        source.rename(target)
        return True


def list_jobs():
    """Track the original at latest and keep Studio jobs pinned."""
    owner = _user()
    metadata = TEMPLATE / "kernel-metadata.json"
    original = json.loads(metadata.read_text(encoding="utf-8"))["id"] if metadata.is_file() else ""
    records = []
    for path in JOBS.glob("*/job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:  # Concurrent sync archived this record after glob().
            continue
        if job["ref"] == f"{owner}/{path.parent.name}" and job["ref"] != original:
            if job.get("cfg"):
                job["cfg"] = migrate_config(job["cfg"])
            records.append(job)
    if original.startswith(owner + "/"):
        records.append(dict(ref=original, name="LoRA Scripts Next · 原始 Notebook", engine="check",
                            state="UNKNOWN", version=None, detail="", url=f"https://www.kaggle.com/code/{original}",
                            created=""))
    return sorted(records, key=lambda j: j["created"], reverse=True)


def _lookup(ref):
    for job in list_jobs():
        if job["ref"] == ref:
            return job
    raise ValueError("该任务不在当前账号的本地记录中")


def _version(job):
    if job["engine"] == "check":
        return job["ref"]
    return f"{job['ref']}/{job['version']}"


def status(ref):
    from kaggle import api
    job = _lookup(ref)
    if job.get("rejected"):
        return job
    result = api.kernels_status(_version(job))
    job.update(state=result.status.name, detail=result.failure_message or "")
    if job["engine"] != "check":
        _save(job)
    return job


def submit(cfg):
    from kaggle import api
    plan = preview(cfg)
    if plan["missing"]:
        raise ValueError("尚未选择 " + "、".join(plan["missing"]))
    if not _submitting.acquire(blocking=False):
        raise ValueError("上一个任务正在提交中，请勿重复点击")
    try:
        c = plan["cfg"]
        for other in list_jobs():
            if (other.get("cfg") == c and other["state"] not in FINAL
                    and status(other["ref"])["state"] not in FINAL):
                raise ValueError(f"同一配置已有未结束的任务 {other['ref']}，请先查看任务状态")
        count = _check_sources(c)
        q = api.quota_view().gpu_quota
        if not q or not q.total_time_allowed:
            raise ValueError("未获取到 GPU 配额，请检查 Kaggle 账号")
        remaining = q.total_time_allowed.total_seconds() - sum(
            t.total_seconds() for t in (q.time_used, q.time_reserved) if t)
        timeout = min(c["timeout_minutes"] * 60, int(remaining))
        if timeout < 60:
            raise ValueError("可用 GPU 配额不足 1 分钟，未提交训练")
        now = datetime.now(timezone.utc)
        slug = f"lora-{c['engine']}-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(6)}"
        ref = f"{_user()}/{slug}"
        nb, meta = _generate(c, ref, count=count, timeout_seconds=timeout)
        folder = JOBS / slug
        folder.mkdir(parents=True)
        nbformat.write(nb, folder / meta["code_file"])
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        job = dict(ref=ref, name=c["output_name"], engine=c["engine"], created=now.isoformat(),
                   url=f"https://www.kaggle.com/code/{ref}", version=1, cfg=c, count=count,
                   timeout_seconds=timeout, state="UNKNOWN", detail="待确认提交状态")
        job["checkpoint_ref"] = _checkpoint_ref(c, ref)
        # Record before the network call, so a dropped response cannot silently start a duplicate job.
        _save(job)
        try:
            result = api.kernels_push(str(folder), timeout=str(timeout), acc="NvidiaTeslaT4")
        except Exception as exc:
            if (isinstance(exc, HTTPError) and exc.response is not None
                    and exc.response.status_code in (400, 401, 403, 404, 422, 429)):
                job.update(state="ERROR", rejected=True, detail=f"Kaggle 拒绝提交（HTTP {exc.response.status_code}）")
                _save(job)
                raise
            raise RuntimeError(f"尚未确认任务 {ref} 是否提交成功，请先检查 Kaggle 任务列表") from exc
        if not result:
            raise RuntimeError(f"Kaggle 响应为空，请先核对 {ref} 的任务状态")
        if result.error:
            job.update(state="ERROR", rejected=True, detail=result.error)
            _save(job)
            raise ValueError(result.error)
        job.update(state="QUEUED", detail="", version=result.version_number or 1)
        if result.invalid_dataset_sources or result.invalid_kernel_sources:
            job.update(detail="Kaggle 报告挂载源无效，请立即查看 Notebook 日志")
        _save(job)
        return job
    finally:
        _submitting.release()


_streams = {}
_stream_lock = Lock()


def display_log(text):
    """Hide GPU samples without dropping progress printed on the same line."""
    if "LORA_GPU " not in text:
        return text
    lines = []
    for line in text.splitlines(keepends=True):
        if "LORA_GPU " in line:
            line = re.sub(r"LORA_GPU \{.*?\}\}", "", line)
            if not line.strip():
                continue
        lines.append(line)
    return "".join(lines)


def _collect_metrics(line, series, marker):
    for part in line.split(marker)[1:]:
        try:
            record, _ = json.JSONDecoder().raw_decode(part)
            step, values = record["step"], record["values"]
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
        if type(step) is not int or not 0 <= step < 2**53 or not isinstance(values, dict):
            continue
        for name, value in values.items():
            if name and type(value) in (int, float) and -math.inf < value < math.inf:
                series.setdefault(name, {})[step] = value


def _follow(version, lines, charts):
    """Keep a single live reader per job. Charts outlive the rolling text window."""
    from kaggle import api
    try:
        with _stream_lock:
            lines.clear()
        for event in api.kernels_logs_stream(version):
            line = event.get("data") or ""
            # Some Kaggle SSE responses omit charset and requests guesses Latin-1.
            if not line.isascii():
                try:
                    line = line.encode("latin-1").decode("utf-8")
                except UnicodeError:
                    pass
            with _stream_lock:
                for marker, series in charts.items():
                    _collect_metrics(line, series, marker)
                visible = display_log(line)
                if visible:
                    lines.append(visible.rstrip()[-4096:])
    except Exception:
        with _stream_lock:
            lines.append("实时日志连接中断，请刷新日志。")


def _read_log(ref, marker=None):
    from kaggle import api
    job = _lookup(ref)
    if job.get("rejected"):
        return job, job["detail"], {}
    if job["state"] not in FINAL:
        job = status(ref)
    version = _version(job)
    with _stream_lock:
        if job["state"] == "RUNNING":
            worker, lines, charts = _streams.get(version, (None, deque(maxlen=1500), {"LORA_TB ": {}, "LORA_GPU ": {}}))
            if not worker or not worker.is_alive():
                worker = Thread(target=_follow, args=(version, lines, charts), daemon=True)
                _streams[version] = (worker, lines, charts)
                worker.start()
            points = {k: v.copy() for k, v in charts.get(marker, {}).items()}
            return job, "\n".join(lines)[-160000:] or "正在连接 Kaggle 实时日志…", points
        _streams.pop(version, None)
    if job["state"] not in FINAL:
        return job, job.get("detail") or "等待 Kaggle 分配运行资源…", {}
    raw = api.kernels_logs(version)
    try:
        events = json.loads(raw)
    except json.JSONDecodeError:
        events = None
    if isinstance(events, list):
        raw = "\n".join(e["data"].rstrip() for e in events if isinstance(e, dict) and e.get("data"))
    series = {}
    if marker:
        _collect_metrics(raw, series, marker)
    else:
        raw = display_log(raw)
    return job, raw[-160000:] or job.get("detail") or "暂无日志", series


def logs(ref):
    return _read_log(ref)[1]


def metrics(ref, marker="LORA_TB "):
    job, _, series = _read_log(ref, marker)
    return {"state": job["state"], "series": {k: sorted(v.items()) for k, v in series.items()}}


OUTPUT_PATTERN = r"\A(?:[\w-][\w.-]*/)*(?:events\.out\.tfevents\.[\w.-]+|(?:steps-rank\d+|metrics)\.jsonl|[\w-][\w.-]*\.(?:safetensors|pt|ckpt|toml|log|png|jpg|webp|txt|bin|pkl|json|wandb))\Z"


def _output_job(ref):
    job = _lookup(ref)
    if job["engine"] == "check":
        raise ValueError("请在原始 Notebook 选择要下载的版本")
    if job.get("rejected"):
        raise ValueError("该任务未提交成功，无云端输出")
    if job["state"] not in FINAL:
        job = status(ref)
    if job["state"] not in FINAL | {"RUNNING", "CANCEL_REQUESTED"}:
        raise ValueError("任务尚未开始，请稍后刷新")
    return job


def _checkpoint_job(ref, dataset):
    job = _lookup(ref)
    if job["engine"] == "check":
        if not isinstance(dataset, str) or not re.fullmatch(re.escape(ref) + r"-ckpt-[a-f0-9]{16}", dataset):
            raise ValueError("请选择原始 Notebook 本次运行产生的私有 Dataset")
        return dict(job, checkpoint_ref=dataset, name="lora")
    if job.get("rejected") or job.get("checkpoint_ref") != ref + "-ckpt":
        raise ValueError("该任务未启用中途权重同步")
    return job


@lru_cache(maxsize=2048)
def _checkpoint_file(dataset_id, ref, version):
    # Published versions are immutable. Cache their metadata, never signed URLs.
    from kaggle import api
    page = api.dataset_list_files(f"{ref}/{version}")
    weights, checksums = [], []
    for item in page.files or []:
        if re.fullmatch(r"lora(?:-(?:step)?[0-9]+)?\.(?:safetensors|pt|ckpt)", item.name) and item.total_bytes > 0:
            weights.append(item)
        match = re.fullmatch(r"sha256-([a-f0-9]{64})\.txt", item.name)
        if match:
            checksums.append(match[1])
    if len(weights) != 1 or len(checksums) != 1:
        raise ValueError("权重文件或校验信息不完整")
    return dict(version=version, name=weights[0].name, bytes=weights[0].total_bytes, sha256=checksums[0])


def checkpoints(ref, dataset=None):
    from kaggle import api
    job = _checkpoint_job(ref, dataset)
    target = job["checkpoint_ref"]
    result = dict(dataset=target, files=[], detail="", state=job["state"])
    try:
        data = checkpoint_dataset(api, target)
    except HTTPError as exc:
        if exc.response is None or exc.response.status_code not in (403, 404):
            raise
        result["detail"] = "尚未找到私有 Dataset 或无权访问，请查看训练日志中的同步状态。"
        return result
    for v in sorted(data.versions or [], key=lambda v: v.version_number, reverse=True):
        if v.status.lower() != "ready":
            result["detail"] = f"版本 v{v.version_number} 尚不可下载 · {v.status}"
            continue
        try:
            item = _checkpoint_file(data.id, target, v.version_number)
            result["files"].append(dict(item, name=job["name"] + item["name"][4:]))
        except (HTTPError, ValueError):
            result["detail"] = f"版本 v{v.version_number} 的文件或校验信息暂不可用，请刷新。"
    return result


def download_checkpoint(ref, version, dataset=None):
    from kaggle import api
    job = _checkpoint_job(ref, dataset)
    target = job["checkpoint_ref"]
    data = checkpoint_dataset(api, target)
    if type(version) is not int or not any(v.version_number == version and v.status.lower() == "ready"
                                          for v in data.versions or []):
        raise ValueError("该版本尚不可下载，请刷新中途权重")
    item = _checkpoint_file(data.id, target, version)
    folder = OUTPUT / target.split("/")[1] / f"v{version}"
    dest = folder / (job["name"] + item["name"][4:])
    if not dest.resolve().is_relative_to(ROOT) or dest.is_symlink():
        raise ValueError("输出目录必须位于当前项目内")
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(path=str(dest), sha256=item["sha256"])
    if dest.exists():
        if dest.stat().st_size == item["bytes"] and checkpoint_sha256(dest) == item["sha256"]:
            return result
        raise ValueError(f"本机已有同名文件但校验不一致，请移走后重试：{dest}")
    with TemporaryDirectory(dir=folder) as tmp:
        api.dataset_download_file(f"{target}/{version}", item["name"], path=tmp, quiet=True, unzip=True)
        path = Path(tmp) / item["name"]
        if (not path.is_file() or path.stat().st_size != item["bytes"]
                or checkpoint_sha256(path) != item["sha256"]):
            raise RuntimeError("权重大小或 SHA-256 不匹配，请重新下载，暂勿停训")
        path.rename(dest)
    return result


def outputs(ref):
    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    job = _output_job(ref)
    # Use the same listing as kernels_output. kernels_list_files can omit directories.
    req = ApiListKernelSessionOutputRequest()
    req.user_name, req.kernel_slug = ref.split("/")
    req.version_label = f"v{job['version']}"
    req.page_size = 200
    files = []
    with api.build_kaggle_client() as client:
        while True:
            page = client.kernels.kernels_api_client.list_kernel_session_output(req)
            if not req.page_token:
                has_log = bool(page.log)
            files.extend(f.file_name for f in page.files or [] if re.fullmatch(OUTPUT_PATTERN, f.file_name))
            if not page.next_page_token:
                break
            req.page_token = page.next_page_token
    return dict(state=job["state"], files=sorted(files), has_log=has_log)


def download(ref, selected=None):
    from kaggle import api
    job = _output_job(ref)
    pattern = OUTPUT_PATTERN
    if selected is not None:
        if not isinstance(selected, list) or any(
                not isinstance(p, str) or not re.fullmatch(OUTPUT_PATTERN, p) for p in selected):
            raise ValueError("无效的输出文件名")
        # The CLI saves the Notebook log independently of the file filter.
        pattern = r"\A(?:" + "|".join(map(re.escape, selected)) + r")\Z" if selected else r"(?!)"
    slug = ref.split("/")[1]
    dest = OUTPUT / f"{slug}-v{job['version']}-{secrets.token_hex(4)}"
    if not dest.resolve().is_relative_to(ROOT):
        raise ValueError("输出目录必须位于当前项目内")
    dest.mkdir(parents=True)
    try:
        files, _ = api.kernels_output(_version(job), str(dest), file_pattern=pattern, page_size=200)
    except Exception as exc:
        raise RuntimeError(f"下载失败，可能存在不完整文件。请检查 {dest} 并重试") from exc
    if not files:
        dest.rmdir()
        if job["state"] not in FINAL:
            raise ValueError("Kaggle 尚未提供可下载的 Output，请稍后刷新")
        raise ValueError("该版本没有可下载的权重、配置或日志")
    names = [Path(p).relative_to(dest).as_posix() for p in files]
    if selected and set(selected) - set(names):
        raise RuntimeError(f"部分所选文件已不可用，请刷新清单。已下载的文件位于 {dest}")
    return {"path": str(dest), "files": names}
