"""Submit one Modal FunctionCall per Studio training job and track its durable artifacts."""
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from io import BytesIO
import json
import re
import secrets
from threading import Lock

import jobs
import modal_runtime as runtime
import modal_storage as storage
from cloud.modal_spec import JOB_ID as _ID


JOBS = jobs.ROOT / ".local/modal-jobs"
_CALL = re.compile(r"fc-[A-Za-z0-9_-]+")
_submitting = Lock()
_saving = Lock()
_syncing = Lock()
_TERMINAL = {"SUCCESS": "COMPLETE", "FAILURE": "ERROR", "INIT_FAILURE": "ERROR",
             "TIMEOUT": "ERROR", "TERMINATED": "CANCEL_ACKNOWLEDGED"}


def _owner():
    workspace = runtime.workspace()
    if not workspace or not re.fullmatch(r"[\w-]+", workspace, re.ASCII):
        raise ValueError("请先连接 Modal 工作区")
    return workspace


def _id(ref):
    if not isinstance(ref, str) or not ref.startswith("modal/") or not _ID.fullmatch(ref[6:]):
        raise ValueError("无效的 Modal 任务标识")
    return ref[6:]


def _path(owner, job_id):
    return JOBS / owner / runtime.ENV / (job_id + ".json")


def _validate(job, owner, job_id):
    if (job["provider"] != "modal" or job["ref"] != "modal/" + job_id
            or job["workspace"] != owner or job["environment"] != runtime.ENV
            or job["engine"] != _ID.fullmatch(job_id)[1]
            or job["cfg"]["engine"] != job["engine"] or job["cfg"]["provider"] != "modal"
            or job["cfg"]["output_name"] != job["name"] or job["cfg"]["data_ref"]
            or not isinstance(job["count"], int) or not isinstance(job["timeout_seconds"], int)
            or job["state"] not in jobs.FINAL | {"QUEUED", "RUNNING", "CANCEL_REQUESTED", "UNKNOWN"}
            or not isinstance(job["created"], str)
            or (job.get("call_id") and not _CALL.fullmatch(job["call_id"]))):
        raise ValueError("Modal 工作区或任务信息不匹配")
    return job


def _lookup(ref):
    owner, job_id = _owner(), _id(ref)
    try:
        data = _path(owner, job_id).read_text(encoding="utf8")
    except FileNotFoundError:
        raise ValueError("当前工作区未找到该任务，请先刷新任务记录") from None
    return _validate(json.loads(data), owner, job_id)


def _save(job):
    path = _path(job["workspace"], _id(job["ref"]))
    with _saving:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Don't resurrect deleted jobs or roll a cancellation back on a concurrent refresh.
        if path.with_suffix(".archived").exists():
            return
        if path.exists():
            old = json.loads(path.read_text(encoding="utf8"))
            if (old["state"] in jobs.FINAL or old["state"] == "CANCEL_REQUESTED") and job["state"] not in jobs.FINAL:
                return
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(path)


def _publish(job):
    job_id = _id(job["ref"])
    data = BytesIO(json.dumps(job, ensure_ascii=False).encode("utf8"))
    with storage.volume("lora-outputs").batch_upload(force=True) as batch:
        batch.put_file(data, f"/{job_id}/job.json")


def _read_json(job_id, name):
    raw = bytearray()
    for block in storage.volume("lora-outputs").read_file(f"/{job_id}/{name}"):
        raw.extend(block)
        if len(raw) > 2_000_000:
            raise ValueError("任务记录过大")
    return json.loads(raw)


def list_jobs():
    owner = _owner()
    records = []
    for path in (JOBS / owner / runtime.ENV).glob("*.json"):
        if _ID.fullmatch(path.stem):
            try:
                records.append(_validate(json.loads(path.read_text(encoding="utf8")), owner, path.stem))
            except FileNotFoundError:
                continue
    return sorted(records, key=lambda j: j["created"], reverse=True)


def _finish(job):
    """Also handle termination before the worker's finally block ran."""
    job.setdefault("finished", datetime.now(timezone.utc).isoformat())
    if not job.get("inputs_cleaned"):
        job["inputs_cleaned"] = storage.cleanup(_id(job["ref"])) is not False
    job.pop("pending_sync", None)
    _save(job)
    try:
        _publish(job)
    except Exception:
        # A later sync can persist cancellation/timeout even without worker status.json.
        job["pending_sync"] = True
        _save(job)
    return job


def sync():
    import modal

    with _syncing:
        owner = _owner()
        local = {_id(j["ref"]): j for j in list_jobs()}
        try:
            remote = {e.path.strip("/") for e in storage.volume("lora-outputs").listdir("/")
                      if _ID.fullmatch(e.path.strip("/"))}
        except modal.exception.NotFoundError:
            # An undeployed workspace has no output Volume yet.
            return dict(jobs=list(local.values()), warning="未找到 lora-outputs，已保留本地记录" if local else "")
        except Exception:
            return dict(jobs=list(local.values()), warning="Modal 任务列表同步失败，已保留本地记录")
        errors = 0
        for job_id in remote:
            current = local.get(job_id)
            if current and current["state"] in jobs.FINAL:
                if not current.get("inputs_cleaned") or current.get("pending_sync"):
                    _finish(current)
                continue
            try:
                job = _validate(_read_json(job_id, "job.json"), owner, job_id)
                if current and current.get("call_id"):
                    if job.get("call_id") and current["call_id"] != job["call_id"]:
                        raise ValueError("任务调用 ID 已变化")
                    if job["state"] not in jobs.FINAL:
                        continue
                if job["state"] in jobs.FINAL and not job.get("inputs_cleaned"):
                    _finish(job)
                else:
                    _save(job)
            except Exception:
                errors += 1
        for job_id in local.keys() - remote:
            if local[job_id]["state"] in jobs.FINAL:
                path = _path(owner, job_id)
                with _saving:
                    if path.exists():
                        path.replace(path.with_suffix(".archived"))
        return dict(jobs=list_jobs(), warning=f"{errors} 个 Modal 任务无法核实，已保留本地记录" if errors else "")


def submit(cfg, estimated_cost, *, expected_workspace):
    import modal

    if not _submitting.acquire(blocking=False):
        raise ValueError("已有 Modal 任务正在提交，请勿重复点击")
    try:
        owner = _owner()
        if owner != expected_workspace:
            raise ValueError("Modal 工作区已变化，请重新确认提交")
        plan = jobs.preview(cfg)
        if plan["missing"]:
            raise ValueError("尚未选择 " + "、".join(plan["missing"]))
        # The scan token is a local capability, not a portable training option.
        saved = dict(plan["cfg"], data_ref="")
        for other in sync()["jobs"]:
            if (other["cfg"] == saved and other["state"] not in jobs.FINAL
                    and status(other["ref"])["state"] not in jobs.FINAL):
                raise ValueError(f"同一配置已有未结束的任务 {other['ref']}，请先查看任务状态")
        now = datetime.now(timezone.utc)
        engine, spec = saved["engine"], saved["modal"]
        job_id = f"lora-{engine}-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(6)}"
        timeout = 60 * saved["timeout_minutes"]
        fn = modal.Function.from_name(runtime.APP, runtime.FUNCTIONS[engine], environment_name=runtime.ENV)
        # Function metrics aggregate all calls of a variant. Keep concurrent runs separate.
        fn = fn.with_options(cpu=spec["cpu"], memory=spec["memory_gib"] * 1024, gpu=spec["gpu"], timeout=timeout,
                             env={"STUDIO_JOB_ID": job_id})
        fn.hydrate()
        job = dict(provider="modal", workspace=owner, environment=runtime.ENV, ref="modal/" + job_id,
                   image=runtime.IMAGES[engine], function_id=fn.object_id,
                   name=saved["output_name"], engine=engine, created=now.isoformat(), version=1,
                   url=f"https://modal.com/apps/{owner}/{runtime.ENV}", cfg=saved, timeout_seconds=timeout,
                   estimated_cost=estimated_cost, state="UNKNOWN", detail="待确认提交状态", call_id=None)
        try:
            job["count"] = storage.stage(plan["cfg"], job_id)
            if owner != _owner():
                raise ValueError("Modal 工作区已变化，请重新确认提交")
            compiled = jobs._plan(saved)
            job["max_train_steps"] = compiled["settings"].get("max_train_steps")
            _publish(job)
            _save(job)
        except Exception:
            if _owner() == owner:
                storage.cleanup(job_id)
            raise
        try:
            call = fn.spawn(job_id, saved, compiled)
        except (modal.exception.InvalidError, modal.exception.NotFoundError, modal.exception.PermissionDeniedError,
                modal.exception.AuthError, modal.exception.ResourceExhaustedError) as exc:
            job.update(state="ERROR", detail=f"Modal 拒绝提交（{type(exc).__name__}），请检查权限、资源和额度。")
            _finish(job)
            raise ValueError(job["detail"]) from exc
        except Exception as exc:
            # A failed response does not mean that the worker wasn't started.
            raise RuntimeError(f"尚未确认 Modal 任务 {job_id} 是否已提交，请刷新任务记录，避免重复提交") from exc
        job.update(call_id=call.object_id, state="QUEUED", detail="", url=f"https://modal.com/id/{call.object_id}")
        _save(job)
        try:
            _publish(job)
        except Exception:
            job["detail"] = "已提交，云端调用 ID 同步暂未成功，请勿重复提交"
            _save(job)
        return job
    finally:
        _submitting.release()


def _input(call, job):
    # Call graphs can lag. Only use a matching root, never another call in the graph.
    for node in call.get_call_graph():
        if node.function_call_id == job["call_id"]:
            name = runtime.FUNCTIONS[job["engine"]]
            if node.function_name not in (name, "modal_app." + name):
                raise ValueError("Modal 调用与训练入口不匹配")
            return node


def status(ref):
    import modal

    job = _lookup(ref)
    if job["state"] in jobs.FINAL:
        return job
    try:
        report = _read_json(_id(ref), "status.json")
    except FileNotFoundError:
        report = {}
    if report.get("call_id"):
        cid = report["call_id"]
        if not _CALL.fullmatch(cid) or job.get("call_id") not in (None, cid):
            raise ValueError("训练任务的调用 ID 不匹配")
        job.update(call_id=cid, url=f"https://modal.com/id/{cid}")
    if report.get("state") in jobs.FINAL:
        job.update(state=report["state"], detail=report.get("detail", ""))
        return _finish(job)
    if job.get("call_id"):
        node = _input(modal.FunctionCall.from_id(job["call_id"]), job)
        if node and node.status.name in _TERMINAL:
            state = _TERMINAL[node.status.name]
            job.update(state=state, detail="Modal · " + node.status.name if state == "ERROR" else "")
            return _finish(job)
        if job["state"] != "CANCEL_REQUESTED":
            started = report.get("state") == "RUNNING" or node and node.task_id
            job.update(state="RUNNING" if started else "QUEUED", detail=report.get("detail", ""))
        _save(job)
    return job


def cancel(ref):
    import modal

    job = _lookup(ref)
    if not job.get("call_id") or job["state"] not in ("QUEUED", "RUNNING"):
        raise ValueError("仅可停止已提交且尚未结束的 Modal 任务")
    job_id = _id(ref)
    remote = _validate(_read_json(job_id, "job.json"), job["workspace"], job_id)
    if (remote.get("call_id") or _read_json(job_id, "status.json").get("call_id")) != job["call_id"]:
        raise ValueError("Modal 任务调用 ID 已变化，请重新同步")
    call = modal.FunctionCall.from_id(job["call_id"])
    node = _input(call, job)
    if not node or node.status.name != "PENDING":
        raise ValueError("无法确认该调用仍在运行，请刷新任务状态")
    call.cancel(terminate_containers=True)
    job.update(state="CANCEL_REQUESTED", detail="正在等待 Modal 确认停止")
    _save(job)
    return job


def delete(ref):
    with _syncing:
        job = status(ref)
        if job["state"] not in jobs.FINAL:
            raise ValueError("请先确认 Modal 任务已经结束")
        job_id = _id(ref)
        remote = _validate(_read_json(job_id, "job.json"), job["workspace"], job_id)
        if remote.get("call_id") and remote["call_id"] != job.get("call_id"):
            raise ValueError("任务调用 ID 已变化，请重新同步")
        if not job.get("inputs_cleaned") and storage.cleanup(job_id) is False:
            raise RuntimeError("暂时无法清理临时训练集，请稍后重试")
        for name in ("lora-checkpoints", "lora-outputs"):
            try:
                storage.volume(name).remove_file("/" + job_id, recursive=True)
            except FileNotFoundError:
                pass
        path = _path(job["workspace"], job_id)
        with _saving:
            path.replace(path.with_suffix(".archived"))


def _log(job, marker=None):
    # Train logs may be long. Retain the tail for display and all chart points.
    tail, points = b"", {}
    try:
        blocks = storage.volume("lora-outputs").read_file(f"/{_id(job['ref'])}/train.log")
        pending = b""
        for block in blocks:
            if marker:
                lines = (pending + block).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    jobs._collect_metrics(line.decode("utf8", "replace"), points, marker)
            else:
                tail = (tail + block)[-640000:]
        if marker and pending:
            jobs._collect_metrics(pending.decode("utf8", "replace"), points, marker)
    except FileNotFoundError:
        pass
    return jobs.display_log(tail.decode("utf8", "replace"))[-160000:] or job["detail"] or "暂无训练日志", points


def logs(ref):
    return _log(_lookup(ref))[0]


_NATIVE_FIELDS = {
    "gpu_memory_avg": ("0/memory_used", 1024),  # GiB to MiB
    "gpu_utilization_avg": ("0/utilization", 100),
    "gpu_power_avg": ("0/power", 1),
    "gpu_temperature_avg": ("0/temperature", 1),
    "memory_usage_avg": ("host/memory_used", 1024),
}


@lru_cache(maxsize=32)
def _native_metrics(function_id, since, until, refresh_minute):
    import modal

    # The SDK returns only complete UTC buckets and limits each series to 500 points.
    minutes = (until - since).total_seconds() / 60
    width = next(n for n in (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60) if minutes <= 499 * n)
    data = modal.Function.from_id(function_id).metrics.export(
        since=since, until=until, groups=["gpu", "memory"], bucket_size=timedelta(minutes=width))
    series = {}
    for name, (key, scale) in _NATIVE_FIELDS.items():
        if name in data.series:
            points = [(max(0, int((p.time - since).total_seconds())), round(p.value * scale, 3))
                      for p in data.series[name].points if p.value is not None]
            if points:
                series[key] = points
    return series, width


def metrics(ref, marker="LORA_TB "):
    job = _lookup(ref)
    points = _log(job, marker)[1]
    result = dict(state=job["state"], series={k: sorted(v.items()) for k, v in points.items()})
    if marker != "LORA_GPU " or not job.get("function_id"):
        return result
    start = datetime.fromisoformat(job["created"])
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    # Include the final minute. Modal may publish the last observations after the call has finished.
    end = start + timedelta(seconds=job["timeout_seconds"], hours=1)
    if job.get("finished"):
        end = min(end, datetime.fromisoformat(job["finished"]))
    until = (min(now, end) + timedelta(minutes=1)).replace(second=0, microsecond=0)
    if until > start:
        try:
            native, width = _native_metrics(job["function_id"], start, until, now)
        except Exception:
            result["warning"] = "暂时无法读取 Modal 原生指标，显示容器采样。"
        else:
            # Keep the higher-frequency trace available for short jobs and peaks.
            result.update(native=native, bucket_minutes=width)
    return result


def _files(job_id):
    import modal

    files = {}
    prefix = job_id + "/"
    for name, alias in (("lora-outputs", ""), ("lora-checkpoints", "checkpoints/")):
        volume = storage.volume(name)
        try:
            entries = volume.listdir("/" + job_id, recursive=True)
        except (FileNotFoundError, modal.exception.NotFoundError):
            continue
        for entry in entries:
            path = entry.path.lstrip("/")
            if entry.type.name != "FILE" or not path.startswith(prefix):
                continue
            rel = path[len(prefix):]
            if not alias and (rel in ("job.json", "status.json") or rel.startswith("checkpoints/")):
                continue
            # The worker copies the final adapter and reports out of the checkpoint tree.
            if alias and rel in files and files[rel][2] == entry.size:
                continue
            if re.fullmatch(jobs.OUTPUT_PATTERN, rel):
                files[alias + rel] = (volume, "/" + path, entry.size)
    return files


def outputs(ref):
    job = _lookup(ref)
    files = _files(_id(ref))
    return dict(state=job["state"], files=sorted(files), has_log="train.log" in files)


def download(ref, selected=None):
    _lookup(ref)
    job_id = _id(ref)
    files = _files(job_id)
    if selected is None:
        selected = list(files)
    if not isinstance(selected, list) or not selected or any(not isinstance(s, str) or s not in files for s in selected):
        raise ValueError("请刷新并选择可下载的任务文件")
    dest = jobs.OUTPUT / f"modal-{job_id}-{secrets.token_hex(4)}"
    if not dest.resolve().is_relative_to(jobs.ROOT):
        raise ValueError("输出目录必须位于当前项目内")
    dest.mkdir(parents=True)
    names = list(dict.fromkeys(selected))
    for name in names:
        volume, remote_path, size = files[name]
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with tmp.open("xb") as f:
            for block in volume.read_file(remote_path):
                f.write(block)
        if tmp.stat().st_size != size:
            raise RuntimeError(f"文件大小与清单不符，请刷新重试：{name}")
        tmp.replace(target)
    return dict(path=str(dest), files=names)
