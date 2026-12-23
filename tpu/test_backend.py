"""Small numerical check. Requires CPU JAX, numpy and torch, not the model or Kaggle."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import torch
from torch.nn import functional as F

from tpu.backend import forward, backward
from tpu.bridge import PROJECTIONS


def reference(x, adapters, frozen, mods, context, angles, scale):
    def linear(key, z):
        down, up = adapters[key]
        return F.linear(z, frozen[key]) + F.linear(F.linear(z, down), up) * scale

    def rotate(z):
        a, b = z.chunk(2, -1)
        return z * angles[0] + torch.cat([-b, a], -1) * angles[1]

    for i, name in enumerate(("self_attn", "cross_attn", "mlp")):
        shift, gain, gate = mods[i]
        z = F.layer_norm(x, (x.shape[-1],), eps=1e-6) * (1 + gain) + shift
        if name == "mlp":
            y = linear("mlp.layer2", F.gelu(linear("mlp.layer1", z)))
        else:
            def project(key, a):
                p = linear(name + "." + key + "_proj", a).reshape(len(a), -1, angles.size(-1))
                if key != "v":
                    p = F.rms_norm(p, (p.shape[-1],), frozen[name + "." + key + "_norm"], 1e-6)
                    if name == "self_attn":
                        p = rotate(p)
                return p.transpose(0, 1)
            kv = z if name == "self_attn" else context
            y = F.scaled_dot_product_attention(project("q", z), project("k", kv), project("v", kv))
            y = linear(name + ".output_proj", y.transpose(0, 1).reshape_as(z))
        x = x + gate * y
    return x


class BlockTest(unittest.TestCase):
    def test_padded_forward_and_all_derivatives(self):
        torch.manual_seed(42)
        n, capacity, d, head = 11, 16, 32, 4
        frozen, adapters = {}, {}
        for key in PROJECTIONS:
            columns = {"cross_attn.k_proj": 16, "cross_attn.v_proj": 16, "mlp.layer2": 64}.get(key, d)
            rows = 64 if key == "mlp.layer1" else d
            frozen[key] = torch.randn(rows, columns) * 0.1
            adapters[key] = [(torch.randn(2, columns) * 0.1).requires_grad_(),
                             (torch.randn(rows, 2) * 0.1).requires_grad_()]
        for kind in ("self", "cross"):
            for qk in ("q", "k"):
                frozen[kind + "_attn." + qk + "_norm"] = torch.rand(head)
        x = torch.randn(n, d, requires_grad=True)
        context = torch.randn(7, 16)
        angles = torch.randn(capacity, 1, head)
        angles = torch.stack([angles.cos(), angles.sin()])
        mods = torch.randn(3, 3, d) * 0.3
        dy = torch.randn(n, d)
        expected = reference(x, adapters, frozen, mods, context, angles[:, :n], 0.5)
        expected.backward(dy)

        def pad(z):
            return F.pad(z, (0, 0, 0, capacity - n))
        inputs = jax.tree_util.tree_map(lambda t: jnp.asarray(t.detach().numpy()),
                                        (pad(x), adapters, frozen, mods, context, angles))
        args = (*inputs, jnp.arange(capacity) < n, 0.5)
        output = forward(*args)
        dx, grads = backward(jnp.asarray(pad(dy).numpy()), *args)

        def compare(a, b):
            np.testing.assert_allclose(np.asarray(a), b.detach().numpy(), atol=3e-6, rtol=1e-4)
        compare(output[:n], expected)
        compare(dx, pad(x.grad))
        for key in PROJECTIONS:
            for grad, param in zip(grads[key], adapters[key]):
                compare(grad, param.grad)


if __name__ == "__main__":
    unittest.main()
