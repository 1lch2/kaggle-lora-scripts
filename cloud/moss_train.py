"""Run the two caches and the DiT in separate processes so VRAM is released."""
_MOSS_METRICS = (
    "loss", "lr", "grad_norm", "loss_scale", "skipped_steps", "nonfinite_steps",
    "step_time", "samples_per_s", "tokens_per_s", "vram_peak_alloc", "vram_peak_reserved", "vram_step_after",
)


def write_moss_event(path, step, timestamp, values):
    # Use the Notebook's TensorBoard package without importing TensorFlow on the training GPU.
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.record_writer import RecordWriter

    path.parent.mkdir(exist_ok=True)
    with path.open("ab") as stream:
        writer = RecordWriter(stream)
        if not stream.tell():
            writer.write(Event(wall_time=timestamp, file_version="brain.Event:2").SerializeToString())
        summary = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in values.items()])
        writer.write(Event(wall_time=timestamp, step=step, summary=summary).SerializeToString())


def train_moss():
    metrics = MOSS_RUN / "metrics.jsonl"
    events = MOSS_RUN / PLAN["logs"] / f"events.out.tfevents.{int(time.time())}.moss"
    offset = 0

    def emit_metrics():
        nonlocal offset, events
        if not metrics.is_file():
            return
        with metrics.open("rb") as stream:
            stream.seek(offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                offset += len(line)
                row = json.loads(line)
                values = {k: row[k] for k in _MOSS_METRICS
                          if type(row.get(k)) in (int, float) and math.isfinite(row[k])}
                print("LORA_TB " + json.dumps(dict(step=row["step"], values=values), separators=(",", ":")), flush=True)
                if events is not None:
                    try:
                        write_moss_event(events, row["step"], row.get("time", time.time()), values)
                    except Exception as exc:
                        print("TensorBoard 事件写入失败，保留 WebUI 曲线和 metrics.jsonl。", type(exc).__name__, flush=True)
                        events = None

    for stage in ("data/cache_text", "data/cache_latents", "train/moss"):
        train = stage == "train/moss"
        config = "studio" if train else "studio_data"
        print("KohakuMossTrainer", stage, flush=True)
        try:
            run(["kogine", "run", f"scripts/{stage}.py", "--config", f"configs/user/{config}.py"],
                on_line=emit_metrics if train else None)
        finally:
            if train:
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
    try:
        with gpu_monitor(NUM_GPUS, ENV):
            train_moss()
    finally:
        if globals().get("cleanup_training_zip"):
            cleanup_training_zip()
        if globals().get("weight_stage"):
            weight_stage.close()
            weight_stage = None
