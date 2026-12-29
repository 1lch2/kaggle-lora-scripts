"""Imported only inside the temporary, pinned sd-scripts runtime."""
import json
import time
from pathlib import Path

import torch


class StepTimer:
    stages = ("forward_s", "backward_s", "reduce_s", "clip_s", "optimizer_s", "finish_s")

    def __init__(self, accelerator, output_dir):
        self.device = accelerator.device
        self.rank = accelerator.process_index
        self.log = Path(output_dir) / f"steps-rank{self.rank}.jsonl"
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(len(self.stages) + 1)]
        self.previous = None

    def begin(self, batch):
        self.start = time.perf_counter()
        self.shape = list(batch["latents"].shape[-2:]) if batch.get("latents") is not None else None
        torch.cuda.reset_peak_memory_stats(self.device)
        self.mark(0)

    def mark(self, index):
        self.events[index].record(torch.cuda.current_stream(self.device))

    def end(self, step, loss, skipped):
        self.mark(6)
        self.events[-1].synchronize()
        now = time.perf_counter()
        row = dict(step=step, seconds=round(now - (self.previous or self.start), 6),
                   gap_s=round(self.start - (self.previous or self.start), 6),
                   rank=self.rank, loss=loss, skipped=skipped,
                   peak_mib=round(torch.cuda.max_memory_allocated(self.device) / 2**20, 1),
                   peak_reserved_mib=round(torch.cuda.max_memory_reserved(self.device) / 2**20, 1))
        if self.shape:
            row.update(latent_h=self.shape[0], latent_w=self.shape[1])
        for stage, start, end in zip(self.stages, self.events, self.events[1:]):
            row[stage] = round(start.elapsed_time(end) / 1000, 6)
        encoded = json.dumps(row, separators=(",", ":"), allow_nan=False)
        with self.log.open("a", encoding="utf8") as stream:
            print(encoded, file=stream)
        if self.rank == 0:
            print("T4_STEP " + encoded, flush=True)
        self.previous = now
