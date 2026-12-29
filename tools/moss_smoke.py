"""Build a private, synthetic 20-step smoke test from the Studio MOSS notebook.

Called locally from the repo root. No upload or GPU submission on import/build.
"""
import nbformat

import jobs
import training


FIXTURE = '''
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from io import BytesIO
from PIL import Image, ImageDraw
from huggingface_hub import hf_hub_download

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
PATHS = {"IMAGE_DIR": str(archive_path)}
for key, folder in (("MODEL", "diffusion_models"), ("QWEN3", "text_encoders"), ("VAE", "vae")):
    file = folder + "/" + INPUTS[key][1]
    print("Comfy-Org/MOSS-Image", file, flush=True)
    PATHS[key] = hf_hub_download("Comfy-Org/MOSS-Image", file, local_dir=root,
                                 revision="2929efe3cdd506c0a430bcfca70a9a8d805cc095", token=False)
'''


def build(ref, timeout=2400):
    config = jobs.normalize(dict(
        engine="moss", **training.MOSS_FILES, output_name="moss_smoke", data_zip=True,
        train_data_dir="shapes.zip", timeout_minutes=timeout // 60, advanced={"max_train_steps": 20}))
    nb, meta = jobs._generate(config, ref, count=10, timeout_seconds=timeout)
    params = next(c for c in nb.cells if c.id == "parameters")
    params.source = params.source.removesuffix(jobs._RESOLVE) + FIXTURE
    meta["dataset_sources"] = []
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    return nb, meta
