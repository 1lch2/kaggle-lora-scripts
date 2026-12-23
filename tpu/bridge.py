"""A private socketpair links Kaggle's JAX interpreter and the pinned PyTorch environment."""
import json
from pathlib import Path
import socket
import subprocess

import numpy as np


def send_array(channel, array):
    a = np.ascontiguousarray(array)
    header = json.dumps([a.dtype.str, a.shape]).encode()
    channel.write(header + b"\n")
    channel.write(memoryview(a).cast("B"))


def read_array(channel):
    header = channel.readline()
    if not header:
        raise EOFError("Peer closed the TPU channel. Check the preceding error.")
    dtype, shape = json.loads(header)
    if np.dtype(dtype) not in (np.dtype("float32"), np.dtype("uint16")):
        raise ValueError(dtype)
    array = np.empty(shape, dtype=dtype)
    if channel.readinto(memoryview(array).cast("B")) != array.nbytes:
        raise EOFError("Incomplete array")
    return array


PROJECTIONS = [f"{kind}_attn.{proj}_proj" for kind in ("self", "cross")
               for proj in ("q", "k", "v", "output")] + ["mlp.layer1", "mlp.layer2"]
BASE = PROJECTIONS + [f"{kind}_attn.{qk}_norm" for kind in ("self", "cross") for qk in ("q", "k")]


class Bridge:
    def __init__(self, interpreter):
        parent, child = socket.socketpair()
        with child:
            fd = child.fileno()
            self.process = subprocess.Popen(
                [interpreter, "-u", str(Path(__file__).with_name("backend.py")), str(fd)],
                pass_fds=(fd,),
            )
        self.channel = parent.makefile("rwb")
        parent.close()
        self.params = []
        self.steps = 0

    def close(self):
        self.channel.close()
        try:
            code = self.process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait()
            raise
        if code:
            raise RuntimeError(f"JAX process exited with {code}")

    def send(self, tensor, bf16=False):
        import torch
        a = tensor.detach()
        a = a.bfloat16().view(torch.uint16) if bf16 else a.float()
        send_array(self.channel, a.numpy())

    def load(self, blocks):
        scales = set()
        for block in blocks:
            for name in PROJECTIONS:
                layer = block.get_submodule(name).forward.__self__
                if not hasattr(layer, "lora_down") or layer.dropout or layer.rank_dropout or layer.module_dropout:
                    raise ValueError(f"Expected standard LoRA without dropout on {name}")
                scales.add(float(layer.multiplier * layer.scale))
                self.params.extend([layer.lora_down.weight, layer.lora_up.weight])
        if len(scales) != 1 or len(self.params) != 560 or not all(p.requires_grad for p in self.params):
            raise ValueError("Expected 280 active LoRA modules with a common scale")
        spec = dict(base=BASE, train=PROJECTIONS, layers=len(blocks), capacity=4096, scale=scales.pop())
        self.channel.write(json.dumps(spec).encode() + b"\n")
        for block in blocks:
            for name in BASE:
                self.send(block.get_submodule(name).weight, bf16=True)
        self.channel.flush()

    def predict(self, x, context, rope, mods):
        import torch
        link = self

        class Transformer(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *params):
                link.channel.write(b"step\n")
                link.send(x.flatten(0, -2), bf16=True)
                link.send(context.flatten(0, -2), bf16=True)
                link.send(rope.flatten(0, -2))
                link.send(mods, bf16=True)
                for p in params:
                    link.send(p)
                link.channel.flush()
                return torch.from_numpy(read_array(link.channel)).view_as(x).to(x.dtype)

            @staticmethod
            def backward(ctx, dy):
                link.send(dy.flatten(0, -2), bf16=True)
                link.channel.flush()
                width = 2 * len(PROJECTIONS)
                result = []
                for _ in range(len(link.params) // width):
                    result[0:0] = [torch.from_numpy(read_array(link.channel)) for _ in range(width)]
                link.steps += 1
                return tuple(result)

        return Transformer.apply(*self.params)

    def run_blocks(self, model, x, t, context, fps=None, padding_mask=None, **kwargs):
        import torch
        if kwargs or x.shape[0] != 1 or x.shape[2] != 1:
            raise ValueError("This backend requires one image and preprocessed context")
        if not self.params:
            self.load(model.blocks)
        # All modulation layers and the text adapter are frozen in this plan.
        with torch.no_grad():
            h, rope, extra = model.prepare_embedded_sequence(x, fps=fps, padding_mask=padding_mask)
            if extra is not None or rope is None:
                raise ValueError("Only Anima RoPE is supported")
            emb, ada = model.t_embedder(t.view(1, 1))
            emb = model.t_embedding_norm(emb)
            mods = torch.stack([
                getattr(block, "adaln_modulation_" + name)(emb) + ada
                for block in model.blocks for name in ("self_attn", "cross_attn", "mlp")
            ]).reshape(len(model.blocks), 3, 3, h.shape[-1])
        h = self.predict(h, context, rope, mods)
        out = model.final_layer(h, emb, adaln_lora_B_T_3D=ada, use_fp32=False)
        return model.unpatchify(out)
