"""Build a private runtime Dataset with a CPU Notebook and attach it to training."""
from pathlib import Path
import json
import re
from threading import Lock

import nbformat

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "environment"
TEMPLATE = ROOT / "cloud/training.ipynb"
_BUILD_LOCK = Lock()
_REV_PATTERN = re.compile(r'^REV = "([a-f0-9]{40})"$', re.M)


def _key(nb):
    cell = next(c for c in nb.cells if c.id == "provision")
    revision = _REV_PATTERN.search(cell.source)
    if not revision:
        raise ValueError("Notebook 中未找到固定的训练引擎版本")
    return revision.group(1)[:12]


def _identity(key):
    from kaggle import api
    user = api.get_config_value("username")
    if not user:
        raise RuntimeError("请先连接 Kaggle 账号")
    return f"{user}/lora-next-build-{key}", f"{user}/lora-next-runtime-{key}"


def _result(ref, dataset, state, detail):
    return dict(ref=ref, dataset=dataset, state=state, ready=state == "COMPLETE",
                url=f"https://www.kaggle.com/code/{ref}", detail=detail,
                dataset_url=f"https://www.kaggle.com/datasets/{dataset}")


def _existing(ref):
    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    from requests.exceptions import HTTPError

    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = ref.split("/")
    try:
        with api.build_kaggle_client() as client:
            return client.kernels.kernels_api_client.get_kernel(request)
    except HTTPError as ex:
        # Kaggle also returns 403 for nonexistent private kernels.
        if ex.response.status_code not in (403, 404):
            raise
        for page in range(1, 101):
            rows = api.kernels_list(mine=True, page=page, page_size=100) or []
            if any(row.ref == ref for row in rows):
                raise
            if len(rows) < 100:
                return None
        raise


def status():
    from kaggle import api
    from assets import list_sources, source_files
    key = _key(nbformat.read(TEMPLATE, as_version=4))
    ref, dataset = _identity(key)

    def result(state, detail):
        return _result(ref, dataset, state, detail)

    existing = next((d for d in list_sources() if d["ref"] == dataset), None)
    if existing:
        if not existing["private"]:
            return result("CONFLICT", "同名 Dataset 并非私有，已阻止使用")
        state = api.dataset_status(dataset)
        if state != "ready":
            if state in {"error", "failed"}:
                return result("CONFLICT", "Dataset 发布失败，请检查 Kaggle 状态")
            return result("RUNNING", f"Kaggle 正在处理 Dataset · {state}")
        files = {f["path"] for f in source_files(dataset)}
        if not {"env-manifest.json", f"core-{key}.pack"}.issubset(files):
            return result("CONFLICT", "同名 Dataset 缺少环境清单或核心文件，已阻止使用")
        return result("COMPLETE", f"私有 Dataset 已就绪 · {key}")

    old = _existing(ref)
    if old is None:
        return result("ABSENT", "尚未构建，仍可使用在线安装")
    if (old.metadata.enable_gpu or old.metadata.enable_tpu or not old.metadata.is_private or
            f"LoRA Next CPU build / {key}" not in old.blob.source):
        return result("CONFLICT", "同名 Notebook 已存在，已阻止覆盖")
    run = api.kernels_status(ref)
    state = run.status.name
    if state == "COMPLETE":
        return result("ERROR", "未找到环境 Dataset，请稍后刷新或检查构建日志")
    return result(state, run.failure_message or
                  {"QUEUED": "CPU 排队中", "RUNNING": "正在 CPU 上构建环境包"}.get(state, state))


def build():
    from kaggle import api
    with _BUILD_LOCK:
        existing = status()
        if existing["state"] not in {"ABSENT", "ERROR", "CANCEL_ACKNOWLEDGED"}:
            return existing
        ref = existing["ref"]
        owner, slug = ref.split("/")
        nb = nbformat.read(BUILD / "build-env.ipynb", as_version=4)
        key = _key(nb)
        if _identity(key)[0] != ref or f'TAG = "{key}"' not in nb.cells[1].source:
            raise ValueError("构建版本与训练 Notebook 不一致")
        nb.cells[1].source = re.sub(r'^OWNER = ".*"$', f'OWNER = "{owner}"', nb.cells[1].source, flags=re.M)
        meta = dict(title=f"LoRA Next Build {key}", language="python", kernel_type="notebook",
                    id=ref, code_file="build-env.ipynb", is_private=True, enable_gpu=False,
                    enable_tpu=False, enable_internet=True, kernel_sources=[], dataset_sources=[],
                    competition_sources=[], model_sources=[])
        nbformat.validate(nb)
        folder = ROOT / ".cache" / slug
        folder.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, folder / meta["code_file"])
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        result = api.kernels_push(str(folder), timeout="2400")
        if not result or result.error:
            raise RuntimeError(result.error if result else "Kaggle 未响应")
        return _result(ref, existing["dataset"], "QUEUED", "已提交私有 CPU 构建任务")


def attach(nb, metadata):
    """Embed offline restoration in the generated Notebook."""
    _, dataset = _identity(_key(nb))
    sources = metadata.setdefault("dataset_sources", [])
    if any(src.split("/")[1] == dataset.split("/")[1] for src in sources):
        raise ValueError("训练数据集名称与环境包冲突，请更换数据集")
    provision = next(c for c in nb.cells if c.id == "provision")
    prefix, marker, _ = provision.source.partition('if not (REPO / ".extracted").exists():')
    if not marker:
        raise ValueError("Notebook 的安装单元格已改变，请检查环境包兼容性")
    sources.append(dataset)
    prefix = prefix.replace("安装独立环境", "恢复独立环境")
    provision.source = prefix + f'PACK_REF = {dataset!r}\n' + (BUILD / "restore.py").read_text(encoding="utf-8")
