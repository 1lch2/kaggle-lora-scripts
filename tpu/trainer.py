"""Run the pinned Anima wrapper, replacing only its stack of trainable DiT blocks."""
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import torch
from accelerate import Accelerator
from prodigyopt import Prodigy
from safetensors import safe_open

from bridge import Bridge

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from mikazuki.anima_backend.upstream import prefer_upstream_imports, resolve_upstream_path

prefer_upstream_imports(resolve_upstream_path(ROOT))
from library import anima_models, strategy_anima

interpreter, config, expected, images = sys.argv[1:]
expected, images = int(expected), int(images)
output = Path(config).parent
state = dict(latents=0, text=0, losses=[], updates=0)


def encode_text(original):
    def encode(self, tokenize_strategy, models, tokens, *args, **kwargs):
        # CPU BF16 kernels on AVX2 can fall back to scalar operations.
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            models[0].float()
            result = original(self, tokenize_strategy, models, tokens, *args, **kwargs)
        if not torch.isfinite(result[0]).all():
            raise FloatingPointError("Non-finite Qwen3 cache")
        state["text"] += len(result[0])
        print("Cached Qwen3", state["text"], "/", images, flush=True)
        return result
    return encode


def adapt_text(original):
    def preprocess(self, source_hidden_states, *args, **kwargs):
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            self.llm_adapter.float()
            result = original(self, source_hidden_states.float(), *args, **kwargs)
        return result.to(source_hidden_states.dtype)
    return preprocess


def count_latents(original):
    def cache(self, vae, image_infos, *args, **kwargs):
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            vae.float()
            result = original(self, vae, image_infos, *args, **kwargs)
        for info in image_infos:
            if info.latents is None or not torch.isfinite(info.latents).all():
                raise RuntimeError("Invalid latent cache")
        state["latents"] += len(image_infos)
        print("Cached latents", state["latents"], "/", images, flush=True)
        return result
    return cache


def check_loss(original):
    def backward(self, loss, *args, **kwargs):
        value = loss.detach().float().item()
        if not math.isfinite(value):
            raise FloatingPointError(f"loss={value}")
        state["losses"].append(value)
        return original(self, loss, *args, **kwargs)
    return backward


def verify_update(original):
    def step(self, *args, **kwargs):
        if not link.params or not all(p.grad is not None for p in link.params):
            raise RuntimeError("Missing adapter gradients")
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in link.params])).item()
        if not math.isfinite(norm) or norm <= 0:
            raise FloatingPointError(f"grad_norm={norm}")
        result = original(self, *args, **kwargs)
        state["updates"] += 1
        print(f"Prodigy step {state['updates']}/{expected} loss={state['losses'][-1]:.7g} grad_norm={norm:.6g}",
              flush=True)
        return result
    return step


def check_weights():
    paths = list(output.glob("*.safetensors"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one checkpoint, got {len(paths)}")
    path = paths[0]
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = f.keys()
        up = [k for k in keys if k.endswith(".lora_up.weight")]
        if len(up) != 280 or len(keys) != 840:
            raise ValueError(f"Invalid Anima adapter count {len(up)} ({len(keys)} tensors)")
        for key in keys:
            weight = f.get_tensor(key)
            if not torch.isfinite(weight).all():
                raise FloatingPointError(key)
            if key.endswith(".weight") and weight.dtype != torch.float16:
                raise TypeError(key)
        changed = sum(bool(f.get_tensor(k).count_nonzero()) for k in up)
        if changed != len(up):
            raise ValueError(f"Only {changed} nonzero up projections")
        metadata = f.metadata() or {}
        fields = {"ss_epoch": "1", "ss_steps": str(expected), "ss_network_module": "networks.lora_anima"}
        if any(metadata.get(key) != value for key, value in fields.items()):
            raise ValueError("Checkpoint metadata does not match this epoch")
        print("Checkpoint metadata", fields)
    return dict(file=path.name, bytes=path.stat().st_size, tensors=len(keys), active=changed,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def forward_blocks(model, *args, **kwargs):
    return link.run_blocks(model, *args, **kwargs)


if __name__ == "__main__":
    link = Bridge(interpreter)
    try:
        text = strategy_anima.AnimaTextEncodingStrategy
        text.encode_tokens = encode_text(text.encode_tokens)
        model = anima_models.Anima
        model._preprocess_text_embeds = adapt_text(model._preprocess_text_embeds)
        cache = strategy_anima.AnimaLatentsCachingStrategy
        cache.cache_batch_latents = count_latents(cache.cache_batch_latents)
        anima_models.Anima.forward_mini_train_dit = forward_blocks
        Accelerator.backward = check_loss(Accelerator.backward)
        Prodigy.step = verify_update(Prodigy.step)
        script = ROOT / "scripts/dev/anima_train_network.py"
        sys.argv = [str(script), "--config_file", config]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        link.close()

    if not (link.steps == state["updates"] == len(state["losses"]) == expected and state["latents"] == state["text"] == images):
        raise RuntimeError(f"Incomplete epoch: {state}, TPU steps={link.steps}")
    state.update(tpu_backward_steps=link.steps, checkpoint=check_weights())
    (output / "verification.json").write_text(json.dumps(state, indent=2))
    print("Verified", state["updates"], "steps", state["checkpoint"])
