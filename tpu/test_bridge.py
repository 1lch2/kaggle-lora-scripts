"""Exercise both directions of the real bridge using a tiny two-layer CPU test."""
import concurrent.futures
import json
import socket
import unittest

import jax
import torch

from tpu.backend import serve
from tpu.bridge import BASE, PROJECTIONS, Bridge


class BridgeTest(unittest.TestCase):
    def test_autograd(self):
        torch.manual_seed(42)
        layers = 2
        left, right = socket.socketpair()
        channel = left.makefile("rwb")
        link = Bridge.__new__(Bridge)
        link.channel = channel
        link.steps = 0
        link.params = []
        dtype = torch.bfloat16

        def worker():
            device = jax.devices("cpu")[0]
            with right, right.makefile("rwb") as stream, jax.default_device(device):
                serve(stream, device)

        with left, concurrent.futures.ThreadPoolExecutor(1) as pool:
            future = pool.submit(worker)
            try:
                spec = dict(base=BASE, train=PROJECTIONS, layers=layers, capacity=16, scale=0.5)
                channel.write(json.dumps(spec).encode() + b"\n")
                for _ in range(layers):
                    for k in BASE:
                        link.send(torch.ones(4) if k.endswith("_norm") else torch.randn(8, 8) * 0.2, bf16=True)
                    for _ in PROJECTIONS:
                        link.params.extend([torch.nn.Parameter(torch.randn(2, 8) * 0.1),
                                            torch.nn.Parameter(torch.zeros(8, 2))])
                optimizer = torch.optim.SGD(link.params, lr=0.01)
                for n in (9, 11):
                    x = torch.randn(1, 1, 1, n, 8, dtype=dtype)
                    context = torch.randn(1, 5, 8, dtype=dtype)
                    rope = torch.randn(n, 1, 1, 4)
                    mods = torch.randn(layers, 3, 3, 8, dtype=dtype)
                    out = link.predict(x, context, rope, mods)
                    self.assertEqual(x.shape, out.shape)
                    optimizer.zero_grad()
                    out.float().square().mean().backward()
                    self.assertTrue(all(p.grad.isfinite().all() for p in link.params))
                    optimizer.step()
                    self.assertTrue(all(p.count_nonzero() > 0 for p in link.params))
                self.assertEqual(link.steps, 2)
            finally:
                channel.close()
                left.close()
                future.result(timeout=60)
