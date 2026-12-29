"""Apply only to the Notebook's ephemeral copy, before Accelerate starts both ranks."""
from pathlib import Path


def replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise RuntimeError(f"固定训练器源码不匹配: {anchor[:70]}")
    return source.replace(anchor, replacement)


def instrument(source):
    lines = [
        ("            for step, batch in enumerate(skipped_dataloader or train_dataloader):",
         "            from library.t4_profile import StepTimer\n"
         "            timer = StepTimer(accelerator, args.output_dir)\n"
         "            for step, batch in enumerate(skipped_dataloader or train_dataloader):"),
        ("                with accelerator.accumulate(training_model):",
         "                timer.begin(batch)\n                with accelerator.accumulate(training_model):"),
        ("                    accelerator.backward(loss)",
         "                    timer.mark(1)\n                    accelerator.backward(loss)\n                    timer.mark(2)"),
        ("                        self.all_reduce_network(accelerator, network)  # sync DDP grad manually",
         "                        self.all_reduce_network(accelerator, network)\n                        timer.mark(3)"),
        ("                    optimizer.step()",
         "                    timer.mark(4)\n                    optimizer.step()\n                    timer.mark(5)"),
        ("                loss_recorder.add(epoch=epoch, step=step, loss=current_loss)",
         "                timer.end(global_step, current_loss, accelerator.optimizer_step_was_skipped)\n"
         "                loss_recorder.add(epoch=epoch, step=step, loss=current_loss)"),
        ('            save_model(ckpt_name, network, global_step, num_train_epochs, force_sync_upload=True)\n\n'
         '            logger.info("model saved.")',
         '            logger.info("T4 benchmark complete, final weight export disabled.")'),
    ]
    for anchor, replacement in lines:
        source = replace_once(source, anchor, replacement)
    return source


def install_experiment(root: Path, timer_source: str, vae_source: str):
    train = root / "train_network.py"
    entry = root / "anima_train_network.py"
    library = root / "library"
    model = library / "anima_models.py"
    # Kohya v0.13.1 gradient_checkpointing_skip_blocks=2. Keep the existing
    # precision, optimizer, gradients and block order. Only recomputation changes.
    enable = "            block.enable_gradient_checkpointing(cpu_offload=cpu_offload, unsloth_offload=unsloth_offload)"
    model_code = replace_once(model.read_text("utf8"), enable, enable + """
        for block in self.blocks[-2:]:
            block.disable_gradient_checkpointing()
        print(f"T4_CHECKPOINT recompute={len(self.blocks)-2}/{len(self.blocks)}", flush=True)""")
    entry_code = replace_once(entry.read_text("utf8"), "        vae = qwen_image_autoencoder_kl.load_vae(",
                              "        from library import qwen_image_autoencoder_kl_2d\n"
                              "        print('T4_VAE 2D', flush=True)\n"
                              "        vae = qwen_image_autoencoder_kl_2d.load_vae(")
    files = {train: instrument(train.read_text("utf8")), entry: entry_code, model: model_code,
             library / "t4_profile.py": timer_source, library / "qwen_image_autoencoder_kl_2d.py": vae_source}
    for path, source in files.items():
        compile(source, str(path), "exec")
    for path, source in files.items():
        path.write_text(source, encoding="utf8")
