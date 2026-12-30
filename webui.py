"""Local browser interface for the signed-in Kaggle CLI account."""
import os
import json
import re
import subprocess
import sys
import webbrowser
from datetime import timezone
from pathlib import Path
from threading import Lock
from urllib.request import ProxyHandler, build_opener

from flask import Flask, Response, abort, jsonify, request
from kaggle import api
from requests import RequestException
from waitress import create_server
from werkzeug.exceptions import HTTPException

import assets
import dataset_manager
import env_pack
import jobs
import job_sync
import moss_pack
import presets
import training
import zip_passwords
from cloud.data_layout import training_choices

ROOT = Path(__file__).resolve().parent
PRESETS = ROOT / ".local" / "presets"
HOST, PORT = "127.0.0.1", 28176
URL = f"http://{HOST}:{PORT}"
app = Flask(__name__, static_folder="web", static_url_path="/static")
app.config.update(MAX_CONTENT_LENGTH=2_000_000, TRUSTED_HOSTS=[HOST, "localhost"])
app.json.ensure_ascii = False
preset_lock = Lock()
transfers = Lock()


@app.before_request
def protect_local():
    # No cross-site access to local previews, credentials or actions.
    if request.host not in (f"{HOST}:{PORT}", f"localhost:{PORT}"):
        abort(403)
    if request.headers.get("Sec-Fetch-Site") == "cross-site" and request.path != "/":
        abort(403)
    if request.method == "POST":
        if request.headers.get("Origin") != f"http://{request.host}" or not request.is_json:
            abort(403)
        if not isinstance(request.get_json(), dict):
            abort(400)


@app.after_request
def private_response(resp):
    resp.headers.update({
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin",
        "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    })
    return resp


@app.errorhandler(Exception)
def failure(exc):
    if isinstance(exc, HTTPException):
        return jsonify(error=exc.description), exc.code
    if isinstance(exc, RequestException):
        code = exc.response.status_code if exc.response is not None else 0
        info = {401:"请重新运行 setup-kaggle.cmd 授权", 403:"无权访问或资源不存在",
                404:"找不到对应资源", 429:"请求过于频繁，请稍后重试"}.get(code, "请检查网络或代理后重试")
        return jsonify(error=f"Kaggle 请求失败 {code or ''} · {info}"), 502
    if isinstance(exc, (ValueError, RuntimeError, FileNotFoundError, PermissionError)):
        return jsonify(error=str(exc)[:600]), 400
    if isinstance(exc, KeyError):
        return jsonify(error=f"缺少字段 {exc}"), 400
    app.logger.exception("Request failed")
    return jsonify(error="操作失败，请查看 WebUI 控制台日志"), 500


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/api/ping")
def ping():
    return "lora-studio-local"


@app.get("/api/config")
def config():
    username = api.get_config_value("username")
    weights = {}
    local = ROOT / ".local/anima-weights.json"
    if local.is_file():
        weights = json.loads(local.read_text(encoding="utf8")).get(username, {})
    return dict(defaults=jobs.defaults(), username=username, weights=weights, schemas=training.SCHEMAS,
                aliases=jobs.ALIASES, moss_defaults=training.MOSS_DEFAULTS, moss_files=training.MOSS_FILES,
                moss_dit_files=training.MOSS_DIT_FILES)


@app.get("/api/quota")
def quota():
    user = api.get_config_value("username")
    if not user:
        raise ValueError("尚未登录，请运行 setup-kaggle.cmd，完成后重启 WebUI")
    result = api.quota_view()
    q = result.gpu_quota
    if q is None:
        raise RuntimeError("未获取到 GPU 配额")
    refresh = result.quota_refresh_time
    if refresh and not refresh.tzinfo:
        refresh = refresh.replace(tzinfo=timezone.utc)
    return dict(username=user, used=q.time_used.total_seconds() if q.time_used else 0,
                reserved=q.time_reserved.total_seconds() if q.time_reserved else 0,
                total=q.total_time_allowed.total_seconds(), refresh=refresh.isoformat() if refresh else None)


def environment_pack():
    engine = request.args.get("engine")
    if engine == "moss":
        return moss_pack
    if engine in (None, "anima", "sdxl"):
        return env_pack
    abort(400)


@app.get("/api/environment")
def environment():
    return environment_pack().status()


@app.post("/api/environment")
def build():
    if request.json.get("confirm") != "CPU":
        abort(400)
    return environment_pack().build()


@app.get("/api/sources")
def sources():
    return jsonify(assets.list_sources())


@app.get("/api/datasets")
def datasets():
    return jsonify(dataset_manager.list_datasets())


@app.post("/api/datasets/delete")
def delete_dataset():
    if request.json.get("confirm") is not True:
        raise ValueError("请确认删除 Dataset")
    if not transfers.acquire(blocking=False):
        raise RuntimeError("已有文件正在传输或任务正在删除，请等待完成")
    try:
        dataset_manager.delete(request.json["ref"], request.json.get("typed_ref"))
        try:
            zip_passwords.save(jobs._user(), request.json["ref"], None, "")
        except RuntimeError:
            return {"ok": True, "warning": "Dataset 已删除，但未能清除本机凭据库中的 ZIP 密码"}
        return {"ok": True}
    finally:
        transfers.release()


@app.get("/api/files")
def files():
    return jsonify(assets.source_files(request.args.get("ref", "")))


@app.get("/api/training-inputs")
def training_inputs():
    files = assets.source_files(request.args.get("ref", ""))
    choices = training_choices([f["path"] for f in files], request.args.get("ext", ".txt"),
                               request.args.get("json") == "1")
    return dict(files=files, choices=choices)


@app.post("/api/browse")
def browse():
    # Tk's Windows dialogs need their own main thread and a desktop session.
    script = """
import tkinter as tk
from tkinter import filedialog
import sys
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
if sys.argv[1] == 'file':
    types = [('ZIP', '*.zip')] if sys.argv[2] == 'data' else [('Safetensors', '*.safetensors')]
    print(filedialog.askopenfilename(parent=root, filetypes=types))
else:
    print(filedialog.askdirectory(parent=root, mustexist=True))
root.destroy()
"""
    mode = "file" if request.json.get("mode") == "file" else "dir"
    kind = "data" if request.json.get("kind") == "data" else "model"
    res = subprocess.run([sys.executable, "-X", "utf8", "-c", script, mode, kind],
                         capture_output=True, text=True, encoding="utf8")
    if res.returncode:
        raise RuntimeError("无法打开文件选择窗口，请直接粘贴完整路径")
    return dict(path=res.stdout.strip())


@app.post("/api/scan")
def scan():
    path = request.json["path"].strip().strip('"')
    if not Path(path).is_absolute() or path.startswith(("\\\\", "//")):
        raise ValueError("请选择本机的完整路径")
    return assets.scan_local(path, request.json["kind"])


@app.get("/api/thumbnail")
def thumbnail():
    data, mime = assets.preview(request.args["token"], request.args["path"])
    return Response(data, mimetype=mime)


@app.post("/api/upload")
def upload():
    data = request.json
    if data.get("confirm") != "private" or not data.get("paths"):
        raise ValueError("请确认上传选中的文件到私有 Dataset")
    if not transfers.acquire(blocking=False):
        raise RuntimeError("已有文件正在传输，请等待完成")
    try:
        return assets.upload(data["token"], data["slug"], data["title"], data["paths"],
                             zip_password=data.get("zip_password", ""))
    finally:
        transfers.release()


@app.post("/api/zip-password")
def zip_password():
    data = request.json
    account, ref, path = jobs._user(), data["ref"], data["path"]
    if not isinstance(path, str) or not path.lower().endswith(".zip"):
        raise ValueError("请选择训练集 ZIP")
    if "password" in data:
        zip_passwords.save(account, ref, path, data["password"])
    return {"saved": bool(zip_passwords.lookup(account, ref, path))}


def _archive_password(cfg):
    if cfg.get("data_zip") and cfg.get("data_ref"):
        return zip_passwords.lookup(jobs._user(), cfg["data_ref"], cfg["train_data_dir"])
    return ""


def preset_path(name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w -]{1,48}", name) or name != name.strip():
        raise ValueError("预设名限 1–48 个字母、汉字、数字、空格、短横线或下划线")
    path = PRESETS / (name + ".toml")
    if os.path.isreserved(path.name):
        raise ValueError("请避开 Windows 保留文件名")
    return path


@app.get("/api/presets")
def list_presets():
    return jsonify(sorted(p.stem for p in PRESETS.glob("*.toml")))


@app.post("/api/presets")
def preset_action():
    data = request.json
    action = data["action"]
    if action == "import":
        return presets.loads(data["text"])
    if action == "export":
        return dict(text=presets.dumps(data["cfg"]))
    path = preset_path(data["name"])
    with preset_lock:
        if action == "load":
            return presets.loads(path.read_text(encoding="utf-8"))
        if action == "save":
            if path.exists() and not data.get("overwrite"):
                return jsonify(error="同名预设已存在，确认覆盖后再保存"), 409
            text = presets.dumps(data["cfg"])
            PRESETS.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_text(text, encoding="utf-8")
            temp.replace(path)
        elif action == "delete" and data.get("confirm") is True:
            path.unlink()
        else:
            abort(400)
    return {"ok": True}


@app.post("/api/preview")
def preview():
    plan = jobs.preview(request.json["cfg"])
    plan["zip_password_saved"] = bool(_archive_password(plan["cfg"]))
    return plan


@app.post("/api/submit")
def submit():
    if request.json.get("confirm") != "T4":
        raise ValueError("请确认使用 T4 额度")
    cfg = jobs.normalize(request.json["cfg"])
    password = _archive_password(cfg)
    if bool(password) != (request.json.get("use_zip_password") is True):
        raise ValueError("ZIP 密码设置已变化，请重新确认训练")
    return jobs.submit(cfg, zip_password=password)


@app.get("/api/jobs")
def history():
    if request.args.get("sync") == "1":
        return jsonify(job_sync.sync())
    return jsonify(jobs.list_jobs())


@app.post("/api/jobs/delete")
def delete_job():
    if request.json.get("confirm") is not True:
        raise ValueError("请确认删除任务")
    if not transfers.acquire(blocking=False):
        raise RuntimeError("已有文件正在传输或任务正在删除，请等待完成")
    try:
        job_sync.delete(request.json["ref"])
        return {"ok": True}
    finally:
        transfers.release()


@app.get("/api/status")
def job_status():
    return jobs.status(request.args["ref"])


@app.get("/api/logs")
def logs():
    return dict(text=jobs.logs(request.args["ref"]))


@app.get("/api/metrics")
def metrics():
    return jobs.metrics(request.args["ref"])


@app.get("/api/performance")
def performance():
    return jobs.metrics(request.args["ref"], "LORA_GPU ")


@app.get("/api/checkpoints")
def checkpoints():
    return jobs.checkpoints(request.args["ref"], request.args.get("dataset"))


@app.post("/api/checkpoints/download")
def download_checkpoint():
    if not transfers.acquire(blocking=False):
        raise RuntimeError("已有文件正在传输，请等待完成")
    try:
        return jobs.download_checkpoint(request.json["ref"], request.json["version"], request.json.get("dataset"))
    finally:
        transfers.release()


@app.get("/api/outputs")
def outputs():
    return jobs.outputs(request.args["ref"])


@app.post("/api/download")
def download():
    if not transfers.acquire(blocking=False):
        raise RuntimeError("已有文件正在传输，请等待完成")
    try:
        return jobs.download(request.json["ref"], request.json.get("files"))
    finally:
        transfers.release()


if __name__ == "__main__":
    if "--open" in sys.argv:
        try:
            with build_opener(ProxyHandler({})).open(URL + "/api/ping", timeout=1) as response:
                if response.read(64) == b"lora-studio-local":
                    webbrowser.open(URL)
                    sys.exit(0)
        except OSError:
            pass
    try:
        server = create_server(app, host=HOST, port=PORT, threads=8, channel_timeout=3600,
                               max_request_body_size=2_000_000)
    except OSError as err:
        sys.exit(f"启动失败，请检查 {URL} 是否已被占用。{err}")
    print(f"LoRA Studio  {URL}    Ctrl+C 停止本地服务", flush=True)
    if "--open" in sys.argv:
        webbrowser.open(URL)
    server.run()
