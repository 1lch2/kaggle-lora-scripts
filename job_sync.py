"""Discover Studio training runs without executing remote Notebook code."""
import ast
from datetime import datetime, timezone
import json
import re
from threading import Lock

import jobs


_syncing = Lock()
_slug = re.compile(r"lora-(anima|sdxl|moss)-([0-9]{8}-[0-9]{6})-[a-f0-9]{12}")


def _parameters(source):
    cells = json.loads(source)["cells"]
    cell = next(c for c in cells if c.get("id") == "parameters" and c["cell_type"] == "code")
    values = {}
    for node in ast.parse("".join(cell["source"])).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        key = node.targets[0].id
        if key in {"ENGINE", "OUTPUT_NAME", "RUN_TRAINING", "INPUTS", "PLAN", "CHECKPOINT_REF",
                   "STUDIO_CONFIG", "STUDIO_COUNT", "STUDIO_TIMEOUT_SECONDS"}:
            values[key] = ast.literal_eval(node.value)
    return values


def _restore(ref, engine, stamp):
    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    created = datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = ref.split("/")
    # Studio creates a new slug per submission. Later manual edits are separate runs.
    request.version_label = "v1"
    with api.build_kaggle_client() as client:
        kernel = client.kernels.kernels_api_client.get_kernel(request)
    if not kernel.metadata.is_private or (kernel.metadata.ref and kernel.metadata.ref != ref):
        raise ValueError("Notebook 账号或可见性不匹配")
    values = _parameters(kernel.blob.source)
    name = values["OUTPUT_NAME"]
    if (values["ENGINE"] != engine or values["RUN_TRAINING"] is not True
            or not re.fullmatch(r"[\w-]{1,64}", name)
            or not {"IMAGE_DIR", "MODEL"}.issubset(values["INPUTS"])
            or "settings" not in values["PLAN"]):
        raise ValueError("无法确认训练参数")
    job = dict(ref=ref, name=name, engine=engine, created=created.isoformat(),
               url=f"https://www.kaggle.com/code/{ref}", version=1, state="UNKNOWN", detail="")
    if values.get("CHECKPOINT_REF") == ref + "-ckpt":
        job["checkpoint_ref"] = values["CHECKPOINT_REF"]
    # Older runs only contain compiled settings, which cannot recreate a complete preset.
    if "STUDIO_CONFIG" in values:
        cfg = values["STUDIO_CONFIG"]
        count, timeout = values["STUDIO_COUNT"], values["STUDIO_TIMEOUT_SECONDS"]
        if (cfg.keys() != jobs.defaults().keys() or cfg["engine"] != engine or cfg["output_name"] != name
                or type(count) is not int or count < 0 or type(timeout) is not int or timeout < 60):
            raise ValueError("任务配置不完整")
        job.update(cfg=jobs.normalize(cfg), count=count, timeout_seconds=timeout)
    return job


def sync():
    from kaggle import api

    with _syncing:
        owner = jobs._user()
        known = {job["ref"] for job in jobs.list_jobs()}
        warnings = []
        failed = 0
        page = 1
        while True:
            try:
                rows = api.kernels_list(mine=True, page=page, page_size=100) or []
            except Exception:
                warnings.append("Kaggle 任务列表同步失败，已保留本地记录")
                break
            for row in rows:
                if not row or row.ref in known or not row.ref.startswith(owner + "/"):
                    continue
                slug = row.ref.split("/", 1)[1]
                match = _slug.fullmatch(slug)
                if not match:
                    continue
                try:
                    job = _restore(row.ref, *match.groups())
                    # Also protect a matching slug cached by another account or a concurrent submit.
                    if not (jobs.JOBS / slug / "job.json").exists():
                        jobs._save(job)
                    known.add(row.ref)
                except Exception:
                    failed += 1
            if len(rows) < 100:
                break
            page += 1
        if failed:
            warnings.append(f"{failed} 个云端任务未能读取或验证，请刷新重试")
        return dict(jobs=jobs.list_jobs(), warning="。".join(warnings))
