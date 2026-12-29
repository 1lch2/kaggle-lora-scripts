"""Build a private, synthetic 20-step smoke test from the Studio MOSS notebook.

Called locally from the repo root. No upload or GPU submission on import/build.
"""
from pathlib import Path

import nbformat

import jobs
import training


def build_weights(owner):
    """Generate the separate CPU notebook that fetches the pinned model files once."""
    slug = "moss-prepare-weights-bf16-te-int8"
    source = Path(__file__).with_name("moss_weights.py").read_text(encoding="utf8")
    template = nbformat.read(jobs.ROOT / "cloud/training.ipynb", 4)
    doc = nbformat.v4.new_notebook(metadata=template.metadata, cells=[
        nbformat.v4.new_code_cell(f"OWNER = {owner!r}", id="settings"),
        nbformat.v4.new_code_cell(source, id="weights"),
    ])
    nbformat.validate(doc)
    meta = dict(title=slug.replace("-", " "), language="python", kernel_type="notebook",
                id=f"{owner}/{slug}", code_file="build.ipynb", is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=True, kernel_sources=[],
                dataset_sources=[], competition_sources=[], model_sources=[])
    return doc, meta


FIXTURE = '''
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from io import BytesIO
from PIL import Image, ImageDraw

scratch = TemporaryDirectory(prefix="moss-smoke-")
root = Path(scratch.name)
archive_path = root / "shapes.zip"
with ZipFile(archive_path, "w") as z:
    for i in range(10):
        shape = "circle" if i < 5 else "rectangle"
        color = ("red", "blue", "green", "orange", "purple")[i % 5]
        name = f"synthetic/{1 if i < 5 else 3}_{shape}/{i}"
        image = Image.new("RGB", (1024, 1024), "white")
        draw = ImageDraw.Draw(image)
        x, y = 110 + 60 * (i % 5), 230 + 12 * i
        draw_shape = draw.ellipse if i < 5 else draw.rectangle
        draw_shape((x, y, x + 460, y + 460), fill=color)
        payload = BytesIO()
        image.save(payload, format="PNG")
        z.writestr(name + ".png", payload.getvalue())
        z.writestr(name + ".txt", f"{color} {shape}, white background, flat illustration")
PATHS = {k: mount(*pair) for k, pair in INPUTS.items() if k != "IMAGE_DIR"}
PATHS["IMAGE_DIR"] = str(archive_path)
'''


def build(ref, timeout=2400, *, precompile=False):
    weights = ref.split("/")[0] + "/moss-image-base-bf16-te-int8"
    config = jobs.normalize(dict(
        engine="moss", **training.MOSS_FILES, model_ref=weights, use_pack=True,
        output_name="moss_smoke", data_zip=True,
        train_data_dir="shapes.zip", timeout_minutes=timeout // 60, advanced={"max_train_steps": 20}))
    nb, meta = jobs._generate(config, ref, count=10, timeout_seconds=timeout)
    params = next(c for c in nb.cells if c.id == "parameters")
    params.source = params.source.removesuffix(jobs._RESOLVE) + jobs._RESOLVE.partition("PATHS =")[0] + FIXTURE
    if precompile:
        if any("/moss-t4-kernels-" in source for source in meta["dataset_sources"]):
            raise ValueError("已有 T4 编译缓存，请直接验证")
        warm = Path(__file__).with_name("moss_precompile.py").read_text(encoding="utf8")
        nb.cells.insert(-1, nbformat.v4.new_code_cell(warm, id="precompile"))
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    return nb, meta
