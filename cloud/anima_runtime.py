"""Use private copies of the pinned wrapper and trainer for this launch only."""
from pathlib import Path
from tempfile import TemporaryDirectory


def _insert_after(source, anchor, extra):
    if source.count(anchor) != 1:
        raise ValueError(f"上游训练器代码不匹配 {anchor.strip()}")
    return source.replace(anchor, anchor + "\n" + extra)


def _anima_trainer(source, staged):
    # The wrapper has already exported both TOMLs with the original mount paths.
    names = {"MODEL": "pretrained_model_name_or_path", "VAE": "vae", "QWEN3": "qwen3"}
    updates = "\n".join(f"        args.{names[key]} = {path!r}" for key, path in staged.items())
    return _insert_after(source, "    def train(self, args):", updates)


def anima_entry(stack, repo, entry, staged):
    if not staged:
        return entry
    try:
        # Keep the wrapper at scripts/<dir>/ so its ROOT and backend checks are unchanged.
        root = Path(stack.enter_context(TemporaryDirectory(dir=repo / "scripts", prefix="studio-")))
        wrapper = _insert_after((repo / entry).read_text("utf8"), "    prefer_upstream_imports(upstream_path)",
                                "    sys.path.insert(0, str(Path(__file__).resolve().parent))")
        trainer = (repo / "vendor/sd-scripts/train_network.py").read_text("utf8")
        files = {Path(entry).name: wrapper, "train_network.py": _anima_trainer(trainer, staged)}
        for name, source in files.items():
            compile(source, name, "exec")
            (root / name).write_text(source, encoding="utf8")
        return str(root / Path(entry).name)
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"无法准备 Anima 临时脚本，使用原训练入口。{exc}", flush=True)
        return entry
