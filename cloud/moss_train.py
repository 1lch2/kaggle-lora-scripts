"""Run the two caches and the DiT in separate processes so VRAM is released."""
def train_moss():
    metrics = MOSS_RUN / "metrics.jsonl"
    offset = 0

    def emit_metrics():
        nonlocal offset
        if not metrics.is_file():
            return
        with metrics.open("rb") as stream:
            stream.seek(offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                offset += len(line)
                row = json.loads(line)
                values = {k: row[k] for k in ("loss", "lr", "grad_norm", "loss_scale", "skipped_steps",
                                              "step_time", "samples_per_s") if k in row and math.isfinite(row[k])}
                print("LORA_TB " + json.dumps(dict(step=row["step"], values=values)), flush=True)

    for stage in ("data/cache_text", "data/cache_latents", "train/moss"):
        train = stage == "train/moss"
        config = "studio" if train else "studio_data"
        print("KohakuMossTrainer", stage, flush=True)
        run(["kogine", "run", f"scripts/{stage}.py", "--config", f"configs/user/{config}.py"],
            on_line=emit_metrics if train else None)
    emit_metrics()
    adapter = MOSS_RUN / "export" / f"{OUTPUT_NAME}-comfy.safetensors"
    run([PYTHON, "-c", """
from safetensors import safe_open
import sys, torch
torch.set_num_threads(1)
with safe_open(sys.argv[1], framework='pt', device='cpu') as f:
    meta = f.metadata()
    if meta.get('kohakumoss_step') != sys.argv[2] or meta.get('kohakumoss_algo') != 'lora':
        raise ValueError('Unexpected MOSS export metadata')
    updated = 0
    for key in f.keys():
        t = f.get_tensor(key)
        if not torch.isfinite(t).all():
            raise ValueError(f'Non-finite tensor: {key}')
        if key.endswith('lora_up.weight') and t.count_nonzero():
            updated += 1
    if not updated:
        raise ValueError('No updated LoRA weights')
    print('Verified MOSS LoRA', sys.argv[1], 'steps', sys.argv[2], 'nonzero up matrices', updated)
""", str(adapter), str(SETTINGS["max_train_steps"])])


if RUN_TRAINING:
    with gpu_monitor(NUM_GPUS, ENV):
        train_moss()
