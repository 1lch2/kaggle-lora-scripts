"""CPU-only KohakuMossTrainer runtime for the current user's private Kaggle account."""
import json
from pathlib import Path

import nbformat
import env_pack

ROOT = Path(__file__).resolve().parent
INSTALL = ROOT / "cloud/moss_install.py"
ENVIRONMENT = ROOT / "environment"


def _version():
    return env_pack._REV_PATTERN.search(INSTALL.read_text(encoding="utf8")).group(1)[:12]


def _identity():
    from kaggle import api
    owner = api.get_config_value("username")
    if not owner:
        raise RuntimeError("请先连接 Kaggle 账号")
    key = _version()
    return f"{owner}/moss-build-{key}", f"{owner}/moss-runtime-{key}"


def _generate():
    ref, dataset = _identity()
    owner, key = ref.split("/")[0], _version()
    template = nbformat.read(ENVIRONMENT / "build-env.ipynb", as_version=4)
    cells = {cell.id: cell for cell in template.cells}
    cells["overview"].source = f"# MOSS CPU build / {key}\n仅在 CPU 会话中构建独立训练环境并发布到当前账号私有 Dataset。"
    cells["settings"].source = cells["settings"].source.split("RUN_TRAINING =")[0] + (
        f"OWNER = {owner!r}\nTAG = {key!r}\nDATASET_REF = {dataset!r}\n"
        'print("目标私有 Dataset", DATASET_REF, flush=True)\n')
    prefix, install, _ = _parts()
    cells["provision"].source = prefix + (
        'ENV.update(UV_MANAGED_PYTHON="1", UV_PYTHON_INSTALL_DIR=str(BASE / "python"),\n'
        '           UV_COMPILE_BYTECODE="1", UV_LINK_MODE="copy", CUDA_VISIBLE_DEVICES="")\n'
        'if (BASE / "python").exists() or venv.exists() or REPO.exists():\n'
        '    raise RuntimeError("请在新的 CPU 会话中构建")\n'
    ) + install
    cells["package"].source = (ENVIRONMENT / "moss_package.py").read_text(encoding="utf8")
    template.cells.remove(cells["preflight"])
    meta = dict(title=f"MOSS Build {key}", language="python", kernel_type="notebook",
                id=ref, code_file="build-moss.ipynb", is_private=True, enable_gpu=False,
                enable_tpu=False, enable_internet=True, kernel_sources=[], dataset_sources=[],
                competition_sources=[], model_sources=[])
    nbformat.validate(template)
    return template, meta


def _parts():
    source = INSTALL.read_text(encoding="utf8")
    prefix, rest = source.split("# Install online\n")
    install, gpu = rest.split("# Verify T4\n")
    return prefix, install, gpu


def status():
    from kaggle import api
    from assets import list_sources, source_files
    ref, dataset = _identity()
    key = _version()

    def result(state, detail):
        return env_pack._result(ref, dataset, state, detail)

    existing = next((d for d in list_sources() if d["ref"] == dataset), None)
    if existing:
        if not existing["private"]:
            return result("CONFLICT", "同名 Dataset 并非私有，已阻止使用")
        state = api.dataset_status(dataset)
        if state in {"error", "failed"}:
            return result("CONFLICT", "Dataset 发布失败，请检查 Kaggle 状态")
        if state != "ready":
            return result("RUNNING", f"Kaggle 正在处理 Dataset · {state}")
        files = {f["path"] for f in source_files(dataset)}
        if not {"env-manifest.json", f"core-{key}.pack", f"torch-{key}.pack"}.issubset(files):
            return result("CONFLICT", "同名 Dataset 缺少 MOSS 环境清单或核心文件")
        return result("COMPLETE", f"MOSS 私有 Dataset 已就绪 · {key}")
    old = env_pack._existing(ref)
    if old is None:
        return result("ABSENT", "尚未构建，仍可使用在线安装")
    if (old.metadata.enable_gpu or old.metadata.enable_tpu or not old.metadata.is_private or
            f"MOSS CPU build / {key}" not in old.blob.source):
        return result("CONFLICT", "同名 Notebook 已存在，已阻止覆盖")
    run = api.kernels_status(ref)
    state = run.status.name
    if state == "COMPLETE":
        return result("ERROR", "未找到环境 Dataset，请稍后刷新或检查构建日志")
    return result(state, run.failure_message or
                  {"QUEUED": "CPU 排队中", "RUNNING": "正在 CPU 上构建环境包"}.get(state, state))


def build():
    from kaggle import api
    with env_pack._BUILD_LOCK:
        existing = status()
        if existing["state"] not in {"ABSENT", "ERROR", "CANCEL_ACKNOWLEDGED"}:
            return existing
        nb, meta = _generate()
        ref = existing["ref"]
        if meta["id"] != ref:
            raise RuntimeError("Kaggle 账号或 MOSS 版本已更改")
        folder = ROOT / ".cache" / ref.split("/")[1]
        folder.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, folder / meta["code_file"])
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        response = api.kernels_push(str(folder), timeout="3600")
        if not response or response.error:
            raise RuntimeError(response.error if response else "Kaggle 未响应")
        return env_pack._result(ref, existing["dataset"], "QUEUED", "已提交私有 CPU 构建任务")


def attach(nb, metadata):
    """Replace just the installer, retaining the training paths and T4 preflight."""
    _, dataset = _identity()
    sources = metadata.setdefault("dataset_sources", [])
    if any(ref.split("/")[1] == dataset.split("/")[1] for ref in sources):
        raise ValueError("训练数据集名称与 MOSS 环境包冲突，请更换数据集")
    provision = next(cell for cell in nb.cells if cell.id == "provision")
    _, install, _ = _parts()
    block = f"# Install online\n{install}# Verify T4\n"
    if block not in provision.source or env_pack._key(nb) != _version():
        raise ValueError("MOSS 安装单元格与当前版本不一致")
    restore = (ENVIRONMENT / "moss_restore.py").read_text(encoding="utf8")
    provision.source = provision.source.replace(block, f"PACK_REF = {dataset!r}\n{restore}\n", 1)
    sources.append(dataset)
    kernels = _kernel_dataset(dataset.split("/")[0], _version())
    if kernels:
        if any(src.split("/")[1] == kernels.split("/")[1] for src in sources):
            raise ValueError("训练数据集名称与 T4 缓存冲突，请更换数据集")
        sources.append(kernels)
    provision.source += f"\nKERNEL_REF = {kernels!r}\n" + (ENVIRONMENT / "moss_kernels.py").read_text(encoding="utf8")


def _kernel_dataset(owner, version):
    from kaggle import api
    from assets import list_sources, source_files
    ref = f"{owner}/moss-t4-kernels-{version}"
    if any(d["ref"] == ref and d["private"] for d in list_sources()):
        if api.dataset_status(ref) == "ready" and {"t4-manifest.json", "t4-kernels.pack"} <= {
                f["path"] for f in source_files(ref)}:
            return ref
    return None
