"""Local ZIP passwords, isolated by Kaggle login, Dataset and archive path."""
import json
import re
from threading import Lock

import keyring
from keyring.errors import NoKeyringError


_lock = Lock()


def validate(password):
    if not isinstance(password, str) or any(c in password for c in "\x00\r\n"):
        raise ValueError("请输入单行 ZIP 解压密码")


def _service(account, ref):
    if not account or not re.fullmatch(r"[\w-]+/[\w-]+", ref, re.ASCII):
        raise ValueError("请先登录并选择 Dataset")
    return f"LoRA Studio ZIP/{account}/{ref}"


def _read(service, account):
    try:
        return json.loads(keyring.get_password(service, account) or "{}")
    except NoKeyringError:
        return {}
    except Exception:
        raise RuntimeError("无法读取系统凭据库中的 ZIP 密码，请检查凭据库是否已解锁") from None


def lookup(account, ref, path):
    with _lock:
        return _read(_service(account, ref), account).get(path, "")


def save(account, ref, path, password):
    """An empty password forgets one archive. A deleted Dataset forgets all."""
    validate(password)
    service = _service(account, ref)
    with _lock:
        entries = _read(service, account)
        if path is None:
            if not entries:
                return
            entries.clear()
        elif password:
            entries[path] = password
        elif entries.pop(path, None) is None:
            return
        try:
            if entries:
                keyring.set_password(service, account, json.dumps(entries, ensure_ascii=False))
            else:
                keyring.delete_password(service, account)
            if _read(service, account) != entries:
                raise RuntimeError("凭据库未保存更改")
        except Exception:
            raise RuntimeError("无法更新 ZIP 密码，请检查本机系统凭据库") from None
