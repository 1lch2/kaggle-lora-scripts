"""Use private copies of the pinned wrapper and trainer for this launch only."""
from pathlib import Path
from tempfile import TemporaryDirectory


def _insert(source, anchor, *, before="", after=""):
    line = "\n" + anchor + "\n"
    if source.count(line) != 1:
        raise ValueError(f"上游训练器代码不匹配 {anchor.strip()}")
    lines = [value for value in (before, anchor, after) if value]
    return source.replace(line, "\n" + "\n".join(lines) + "\n")


def keep_anima_tail(gpu, plan):
    # Keeping activations consumes extra VRAM. Stay within the tested T4 workload.
    settings = plan["settings"]
    resolution = plan["dataset"]["resolution"]
    longest = resolution if isinstance(resolution, int) else max(resolution)
    return ("T4" in gpu.split() and longest <= 1024 and settings["train_batch_size"] == 1
            and settings.get("gradient_checkpointing") and settings.get("cache_latents")
            and settings.get("cache_text_encoder_outputs")
            and not any(settings.get(key) for key in (
                "blocks_to_swap", "cpu_offload_checkpointing", "unsloth_offload_checkpointing")))


def _anima_trainer(source, staged, keep_tail, modal_tail_blocks=0):
    # The wrapper has already exported both TOMLs with the original mount paths.
    names = {"MODEL": "pretrained_model_name_or_path", "VAE": "vae", "QWEN3": "qwen3"}
    updates = "\n".join(f"        args.{names[key]} = {path!r}" for key, path in staged.items())
    source = _insert(source, "    def train(self, args):", after=updates)
    if keep_tail or modal_tail_blocks:
        count = 2 if keep_tail else modal_tail_blocks
        message = "Anima T4 · 末尾两个 Block 保留激活" if keep_tail else f"Anima Modal · 末尾 {count} 个 Block 保留激活"
        source = _insert(source, "                unet.enable_gradient_checkpointing()",
                         after=f"                for block in unet.blocks[-{count}:]:\n"
                               "                    block.disable_gradient_checkpointing()\n"
                               f"                accelerator.print({message!r})")
    source = _insert(source, "            for step, batch in enumerate(skipped_dataloader or train_dataloader):",
                     before="            from studio_profile import StepTimer\n"
                            "            timer = StepTimer(accelerator, args.output_dir)")
    source = _insert(source, "                with accelerator.accumulate(training_model):",
                     before="                timer.begin(batch)")
    source = _insert(source, "                    accelerator.backward(loss)",
                     before="                    timer.mark(1)", after="                    timer.mark(2)")
    source = _insert(source, "                        self.all_reduce_network(accelerator, network)  # sync DDP grad manually",
                     after="                        timer.mark(3)")
    source = _insert(source, "                    optimizer.step()",
                     before="                    timer.mark(4)", after="                    timer.mark(5)")
    return _insert(source, "                current_loss = loss.detach().item()",
                   after="                if accelerator.sync_gradients:\n"
                         "                    timer.end(global_step, current_loss, accelerator.optimizer_step_was_skipped)")


def anima_entry(stack, repo, entry, staged, profile, *, keep_tail=False, modal_tail_blocks=0):
    try:
        # Keep the wrapper at scripts/<dir>/ so its ROOT and backend checks are unchanged.
        root = Path(stack.enter_context(TemporaryDirectory(dir=repo / "scripts", prefix="studio-")))
        wrapper = _insert((repo / entry).read_text("utf8"), "    prefer_upstream_imports(upstream_path)",
                          after="    sys.path.insert(0, str(Path(__file__).resolve().parent))")
        trainer = (repo / "vendor/sd-scripts/train_network.py").read_text("utf8")
        files = {Path(entry).name: wrapper, "train_network.py": _anima_trainer(trainer, staged, keep_tail, modal_tail_blocks),
                 "studio_profile.py": profile}
        for name, source in files.items():
            compile(source, name, "exec")
            (root / name).write_text(source, encoding="utf8")
        return str(root / Path(entry).name)
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"无法准备 Anima 临时脚本，使用原训练入口。{exc}", flush=True)
        return entry
