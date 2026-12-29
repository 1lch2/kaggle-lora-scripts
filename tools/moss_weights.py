"""CPU Notebook cell. Publish the three verified MOSS files in a new private Dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys

from huggingface_hub import hf_hub_download

if importlib.util.find_spec("kaggle") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle==2.2.5", "six"], check=True)
from kaggle import api

repo = "Comfy-Org/MOSS-Image"
revision = "2929efe3cdd506c0a430bcfca70a9a8d805cc095"
files = {
    "diffusion_models/moss_image_base_bf16.safetensors":
        (10164655808, "cacd158728a1fb9e57c408a922b54752ec71fceb566b3821269927964e62b41f"),
    "text_encoders/qwen3.5_9b_int8_convrot.safetensors":
        (9748121532, "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a"),
    "vae/flux2-vae_small.safetensors":
        (249521340, "d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b"),
}
account = api.get_config_value("username")
if account and account != OWNER:
    raise RuntimeError("Kaggle account mismatch")
slug = "moss-image-base-bf16-te-int8"
with TemporaryDirectory(dir="/tmp") as tmp:
    root = Path(tmp)
    payload = root / "payload"
    payload.mkdir()
    if shutil.disk_usage(root).free < sum(size for size, _ in files.values()):
        raise RuntimeError("Insufficient space in /tmp")
    for name, (size, expected) in files.items():
        print("Downloading", name, flush=True)
        src = Path(hf_hub_download(repo, name, revision=revision, local_dir=root, token=False))
        with src.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected or src.stat().st_size != size:
            raise ValueError(f"Model integrity check failed: {name}")
        src.rename(payload / src.name)
        print("Verified", name, size, digest, flush=True)
    manifest = dict(source=repo, revision=revision, files=files)
    (payload / "moss-weights.json").write_text(json.dumps(manifest, indent=2))
    metadata = dict(id=f"{OWNER}/{slug}", title=slug.replace("-", " "), licenses=[dict(name="unknown")])
    (payload / "dataset-metadata.json").write_text(json.dumps(metadata))
    print("Publishing private Dataset", metadata["id"], flush=True)
    result = api.dataset_create_new(str(payload), public=False, quiet=True, convert_to_csv=False)
    if not result or result.error or str(result.status).lower() == "error":
        raise RuntimeError(result.error if result else "No Dataset response")
    print("Submitted", metadata["id"])
