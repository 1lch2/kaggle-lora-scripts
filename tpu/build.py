"""Build the standalone Kaggle notebook without notebook outputs or account metadata."""
import json
from pathlib import Path

import nbformat as nb

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "anima-lora-tpu-v5e.ipynb"


def read(path):
    return (HERE / path).read_text(encoding="utf8").strip()


def build():
    plan = json.loads(read("plan.json"))
    cells = []

    def add(name, source, markdown=False):
        factory = nb.v4.new_markdown_cell if markdown else nb.v4.new_code_cell
        if not markdown:
            compile(source, name, "exec")
        cells.append(factory(source.strip(), id=name))

    add("overview", """# Anima LoRA · Kaggle TPU v5e

使用单个 TPU 芯片，batch size 为 1。挂载 Anima 底模、VAE、Qwen3、训练集和固定版本的环境包。
运行全部单元格会消耗 TPU 配额并训练一轮，最终 LoRA 和校验结果保存在 Output。""", True)
    add("parameters", 'import json\nREV = "26863d6df9e72b37f3abef2b21d619f9bb8a61ed"\n'
        + "PLAN = json.loads(r'''" + json.dumps(plan, ensure_ascii=False, indent=2) + "''')")
    add("inspect", read("inputs.py") + """

PATHS, source = resolve_inputs("/kaggle/input", PLAN, REV)
expected_steps = check_images(PATHS, PLAN)
print("单芯片 · 1 epoch · steps", expected_steps)
""")
    add("provision", read("provision.py"))
    for file in ("bridge", "backend", "trainer"):
        add(file, f"(BASE / '{file}.py').write_text(" + "r'''" + read(file + ".py") + "\n''', encoding='utf8')")
    add("preflight", read("preflight.py"))
    add("config", read("../cloud/config_files.py") + """

folder = Path("/kaggle/working") / PLAN["output"]
folder.mkdir(exist_ok=True)
train_config, dataset_config = render_files(PLAN, stage_weights(), folder)
config_path = folder / "train.toml"
config_path.write_text(train_config, encoding="utf8")
(folder / "dataset.toml").write_text(dataset_config, encoding="utf8")
print(train_config)
""")
    add("train", read("run.py"))
    doc = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    })
    nb.validate(doc)
    return doc


if __name__ == "__main__":
    nb.write(build(), NOTEBOOK)
