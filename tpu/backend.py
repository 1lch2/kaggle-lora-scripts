"""JAX computation for the trainable part of Anima. All arrays live on one TPU."""
import sys

import jax
import jax.numpy as jnp
import numpy as np


def tpu():
    device = jax.devices("tpu")[0]
    if device.platform != "tpu" or not any(v in device.device_kind.lower() for v in ("v5 lite", "v5e")):
        raise RuntimeError(f"Expected TPU v5e, got {device}")
    print(f"JAX {jax.__version__} | {device.device_kind} | {device} | single device", flush=True)
    return device


def norm(x, center):
    y = x.astype(jnp.float32)
    if center:
        y = y - jnp.mean(y, -1, keepdims=True)
    return (y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + 1e-6)).astype(x.dtype)


def rotary(x, angles):
    left, right = jnp.split(x, 2, axis=-1)
    return x * angles[0] + jnp.concatenate((-right, left), axis=-1) * angles[1]


def block(x, adapters, frozen, modulation, context, angles, valid, scale):
    """One image, flattened spatial axes. Only keys beyond the real patch count are masked."""
    def linear(name, z):
        down, up = adapters[name]
        delta = (z @ down.astype(z.dtype).T) @ up.astype(z.dtype).T
        return z @ frozen[name].T + delta * scale

    def attend(name, z):
        def project(key, src):
            values = linear(name + "." + key + "_proj", src)
            return values.reshape(len(src), -1, angles.shape[-1])

        image = name == "self_attn"
        kv = z if image else context
        q = norm(project("q", z), False) * frozen[name + ".q_norm"]
        k = norm(project("k", kv), False) * frozen[name + ".k_norm"]
        v = project("v", kv)
        if image:
            q, k = rotary(q, angles), rotary(k, angles)
        # Group heads to bound the live score matrix during recomputation on 16 GiB chips.
        def group(inputs):
            qh, kh, vh = inputs
            logits = jnp.einsum("nhd,mhd->hnm", qh, kh, preferred_element_type=jnp.float32)
            logits *= qh.shape[-1] ** -0.5
            if image:
                logits = jnp.where(valid, logits, -jnp.inf)
            p = jax.nn.softmax(logits, axis=-1).astype(vh.dtype)
            return jnp.einsum("hnm,mhd->nhd", p, vh)

        def groups(a):
            count = max(1, a.shape[1] // 4)
            return a.reshape(len(a), count, -1, a.shape[-1]).swapaxes(0, 1)

        result = jax.lax.map(jax.checkpoint(group), (groups(q), groups(k), groups(v)))
        return linear(name + ".output_proj", result.swapaxes(0, 1).reshape(z.shape))

    for index, name in enumerate(("self_attn", "cross_attn", "mlp")):
        shift, gain, gate = modulation[index]
        z = norm(x, True) * (1 + gain) + shift
        if name == "mlp":
            out = linear("mlp.layer2", jax.nn.gelu(linear("mlp.layer1", z), approximate=False))
        else:
            out = attend(name, z)
        x = x + gate * out
    return x


forward = jax.jit(block)


@jax.jit
def backward(dy, x, adapters, *static_inputs):
    # Recompute one checkpointed block. No derivative is taken for the frozen base.
    _, pullback = jax.vjp(lambda a, b: block(a, b, *static_inputs), x, adapters)
    return pullback(dy)


def serve(channel, device):
    import json
    if __package__:
        from .bridge import read_array, send_array
    else:
        from bridge import read_array, send_array

    header = channel.readline()
    if not header:
        return
    spec = json.loads(header)
    dtype = jnp.bfloat16

    def read():
        a = read_array(channel)
        if a.dtype == np.uint16:
            a = a.view(jnp.bfloat16)
        return jax.device_put(a, device)

    def send(a):
        if a.devices() != {device}:
            raise RuntimeError("Unexpected device placement")
        send_array(channel, np.asarray(a.astype(jnp.float32)))

    weights = [{k: read() for k in spec["base"]} for _ in range(spec["layers"])]
    jax.block_until_ready(weights)
    print(f"{device.platform} resident: {len(weights)} blocks, {len(spec['train'])} LoRA projections per block", flush=True)
    step = 0
    while channel.readline() == b"step\n":
        x, context, rope, mods = (read() for _ in range(4))
        n = x.shape[0]
        capacity = spec["capacity"]
        if n > capacity:
            raise ValueError(f"{n} > {capacity} patches")
        x = jnp.pad(x, ((0, capacity - n), (0, 0)))
        rope = jnp.pad(rope, ((0, capacity - n), (0, 0)))[:, None, :]
        angles = jnp.stack([jnp.cos(rope), jnp.sin(rope)]).astype(dtype)
        valid = jnp.arange(capacity) < n
        common = (context, angles, valid, spec["scale"])
        saved = []
        for i, base in enumerate(weights):
            train = {k: (read(), read()) for k in spec["train"]}
            args = (x, train, base, mods[i], *common)
            saved.append(args)
            x = forward(*args)
        send(x[:n])
        channel.flush()
        dy = jnp.pad(read(), ((0, capacity - n), (0, 0)))
        for args in reversed(saved):
            dy, grads = backward(dy, *args)
            for k in spec["train"]:
                for grad in grads[k]:
                    send(grad)
        channel.flush()
        step += 1
        if step == 1 or step % 10 == 0:
            print(device.platform, "backward", step, "patches", n, "memory", device.memory_stats(), flush=True)


if __name__ == "__main__":
    import socket
    device = tpu()
    with jax.default_device(device):
        if sys.argv[1] == "probe":
            a = jax.device_put(np.eye(128, dtype="float32"), device)
            print("TPU matmul", float((a @ a).sum()), flush=True)
        else:
            with socket.socket(fileno=int(sys.argv[1])) as conn, conn.makefile("rwb") as stream:
                serve(stream, device)
