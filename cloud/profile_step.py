"""Host timings for the temporary Anima runtime. Never synchronize CUDA here."""
import json
import math
import os
import time
from pathlib import Path


class StepTimer:
    stages = ("forward_s", "backward_s", "reduce_s", "clip_s", "optimizer_s", "finish_s")

    def __init__(self, accelerator, output_dir):
        self.rank = accelerator.process_index
        self.log = Path(output_dir) / f"steps-rank{self.rank}.jsonl"
        self.previous = None
        self.batches = 0
        self.modal = bool(os.environ.get("STUDIO_JOB_ID"))

    def begin(self, batch):
        if self.log is None:
            return
        now = time.perf_counter()
        if not self.batches:
            self.start = self.previous if self.previous is not None else now
            if self.modal and self.previous is None:
                print("LORA_TRAIN_START", time.time(), flush=True)
            self.totals = [0.0] * len(self.stages)
            self.samples = 0
        self.batches += 1
        self.last = now
        latents = batch.get("latents")
        self.shape = latents.shape[-2:] if latents is not None else ()
        images = latents if latents is not None else batch.get("images")
        if images is not None:
            self.samples += int(images.shape[0])

    def mark(self, index):
        if self.log is None:
            return
        now = time.perf_counter()
        self.totals[index - 1] += now - self.last
        self.last = now

    def end(self, step, loss, skipped):
        if self.log is None:
            return
        self.mark(6)
        self.previous = self.last
        elapsed = self.last - self.start
        # Gaps include fetching batches and work between accumulation passes.
        row = dict(step=step, rank=self.rank, clock="host", microbatches=self.batches,
                   seconds=round(elapsed, 6), gap_s=round(elapsed - sum(self.totals), 6),
                   loss=loss if math.isfinite(loss) else None, skipped=skipped)
        if len(self.shape) == 2:
            row.update(latent_h=self.shape[0], latent_w=self.shape[1])
        if self.samples:
            row["samples"] = self.samples
        row.update((key, round(value, 6)) for key, value in zip(self.stages, self.totals))
        if self.modal:
            # Modal reports minute averages. Capture the allocator high-water marks without a CUDA sync.
            import torch
            import resource
            row.update(timestamp=time.time(), vram_allocated_peak=torch.cuda.max_memory_allocated(),
                       vram_reserved_peak=torch.cuda.max_memory_reserved(),
                       process_rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            for name in ("current", "peak"):
                try:
                    row["cgroup_memory_" + name] = int(Path("/sys/fs/cgroup/memory." + name).read_text())
                except (OSError, ValueError):
                    pass
        self.batches = 0
        try:
            encoded = json.dumps(row, separators=(",", ":"), allow_nan=False)
            with self.log.open("a", encoding="utf8") as stream:
                stream.write(encoded + "\n")
        except (OSError, TypeError, ValueError) as exc:
            self.log = None
            print(f"GPU {self.rank} 停止记录逐步耗时，训练继续。{exc}", flush=True)
