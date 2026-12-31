"""Modal account and metering for the local Studio. Import the SDK only after login."""
import json
from functools import cache
import os
from pathlib import Path
import subprocess
import sys

from cloud.modal_spec import ANIMA_AUTO_TAG, APP, ENV, FUNCTIONS, IMAGES, VOLUMES


@cache
def workspace():
    import modal
    w = modal.Workspace.from_context()
    w.hydrate()
    if not w.name:
        raise ValueError("未连接 Modal 工作区")
    return w.name


def refresh_login():
    # Modal 1.7 caches the profile at import and the authenticated client on first use.
    if "modal.config" not in sys.modules:
        return
    import modal.config

    workspace.cache_clear()
    modal.config._user_config = modal.config._read_user_config()
    # _set_profile also exports MODAL_PROFILE, pinning subsequent CLI logins to the old profile.
    modal.config._profile = os.environ.get("MODAL_PROFILE") or modal.config._config_active_profile()
    modal.Client.from_env().close()


def account():
    # Modal reads the active profile once, on import. Let the login CLI create it first.
    path = Path(os.environ.get("MODAL_CONFIG_PATH") or "~/.modal.toml").expanduser()
    if not path.is_file() and not any(k.startswith(("MODAL_TOKEN_", "MODAL_ACCESS_", "MODAL_OIDC_", "MODAL_OAUTH_"))
                                      for k in os.environ):
        return dict(username="", environment=ENV, error="")
    try:
        return dict(username=workspace(), environment=ENV, error="")
    except Exception:
        return dict(username="", environment=ENV, error="未能验证 Modal 登录，请检查网络或 CLI 授权")


def quota():
    import modal
    w = modal.Workspace.from_context()
    bill = w.billing.summary()
    prices = w.billing.rates()
    rates = {gpu: float(prices["gpu_hour_cost_" + code]) for gpu, code in (
        ("L4", "l4"), ("A10", "a10g"), ("L40S", "l40s"), ("A100-40GB", "a100_40gb"))}
    rates.update(cpu=float(prices["cpu_hour_cost"]), memory=float(prices["mem_gib_hour_cost"]))
    # The SDK reports credits applied, not a real-time balance or the user's budget.
    used = abs(float(bill.adjustments.get("Credits", 0)))
    return dict(username=w.name, total=30, used=used, reserved=0, remaining=max(0, 30 - used),
                billed=float(bill.billed_cost), rates=rates)


def check_budget(cfg, data):
    q = quota()
    if data.get("workspace") != q["username"]:
        raise ValueError("Modal 工作区已变更，请刷新页面")
    r, m = q["rates"], cfg["modal"]
    amount = (r[m["gpu"]] + r["cpu"] * m["cpu"] + r["memory"] * m["memory_gib"]) * cfg["timeout_minutes"] / 60
    estimate = data.get("estimated_cost")
    if type(estimate) not in (float, int) or not abs(estimate - amount) <= .00501:
        raise ValueError("费用估算已变化，请重新确认")
    if amount > q["remaining"] and data.get("allow_overage") is not True:
        raise ValueError("按时限预计费用已超过剩余免费额度，请重新确认自费风险")
    return round(amount, 2)


def image_names():
    # Image.from_name is lazy. The CLI exposes an actual read-only list of published tags.
    cmd = [sys.executable, "-X", "utf8", "-m", "modal", "image", "names", "list",
           "--env", ENV, "--prefix", "lora-", "--json"]
    result = subprocess.run(cmd, capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError("未能读取 Modal 镜像，请检查 CLI 登录及代理")
    return {item["tag"] for item in json.loads(result.stdout)}


def environment(engine):
    import modal
    if engine not in FUNCTIONS:
        raise ValueError("Modal 仅支持 Anima 和 MOSS-Image")
    user = workspace()
    images = image_names()
    volumes = {vol.name for vol in modal.Volume.objects.list(environment_name=ENV)}
    try:
        modal.Function.from_name(APP, FUNCTIONS[engine], environment_name=ENV).hydrate()
        deployed = True
    except modal.exception.NotFoundError:
        deployed = False
    missing = [name for name in VOLUMES if name not in volumes]
    issues = []
    if IMAGES[engine] not in images:
        issues.append("缺少训练镜像 " + IMAGES[engine])
    if missing:
        issues.append("缺少卷 " + "、".join(missing))
    if not deployed:
        issues.append("训练入口尚未部署")
    result = dict(ready=not issues, image=IMAGES[engine], models="lora-models" in volumes,
                  app=deployed, workspace=user, environment=ENV, detail="。".join(issues) or "镜像、训练入口和存储卷已就绪",
                  url=f"https://modal.com/apps/{user}/{ENV}")
    if deployed and engine == "anima":
        tags = modal.App.lookup(APP, environment_name=ENV).get_tags()
        result["anima_auto"] = tags.get(ANIMA_AUTO_TAG) == "auto"
        if not result["anima_auto"] and not issues:
            result["detail"] = "当前入口可训练。更新训练入口后，Anima 可自动选择保留激活的层数。"
    return result


def deploy(engine, expected_workspace):
    import modal
    if engine not in FUNCTIONS or workspace() != expected_workspace:
        raise ValueError("请检查工作区和训练引擎")
    missing = set(IMAGES.values()) - image_names()
    if missing:
        raise ValueError("部署前请先在工作区构建镜像 " + "、".join(sorted(missing)))
    for name in VOLUMES:
        modal.Volume.objects.create(name, version=2, allow_existing=True, environment_name=ENV)
    from cloud.modal_app import app
    app.deploy(environment_name=ENV)
    for name in FUNCTIONS.values():
        # Both named functions deploy CPU-only. Only a confirmed submission overrides the GPU.
        modal.Function.from_name(APP, name, environment_name=ENV).remote()
    return environment(engine)
