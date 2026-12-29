"""Private, disposable KohakuMossTrainer install for a single Kaggle T4."""
import tempfile

REV = "78416a26f947ea075feb1c4d48db5f069d515c02"
BASE = Path(tempfile.mkdtemp(prefix="moss-"))
REPO = BASE / ("KohakuMossTrainer-" + REV)
ENV = dict(os.environ, UV_CACHE_DIR=str(BASE / "uv-cache"), HF_HOME=str(BASE / "hf"),
           PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="0",
           UV_HTTP_TIMEOUT="180", HF_HUB_DISABLE_PROGRESS_BARS="1")
for key in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
    ENV.pop(key, None)


def run(args, on_line=None):
    with subprocess.Popen(args, cwd=REPO, env=ENV, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if on_line is not None:
                on_line()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, args)


print(subprocess.check_output(["nvidia-smi"], text=True), flush=True)
archive = BASE / "trainer.zip"
with urllib.request.urlopen(f"https://codeload.github.com/KohakuBlueleaf/KohakuMossTrainer/zip/{REV}",
                            timeout=120) as response, archive.open("wb") as dest:
    shutil.copyfileobj(response, dest)
with zipfile.ZipFile(archive) as source:
    if source.comment != REV.encode("ascii"):
        raise RuntimeError("KohakuMossTrainer 源码提交与固定版本不符")
    source.extractall(BASE)
tools = BASE / "tools"
run([sys.executable, "-m", "pip", "install", "-q", "--target", str(tools), "uv==0.10.8"])
uv = str(tools / "bin/uv")
venv = BASE / "venv"
PYTHON = str(venv / "bin/python")
run([uv, "venv", "--python", "3.12", str(venv)])
ENV["PATH"] = str(venv / "bin") + os.pathsep + ENV["PATH"]
pip = [uv, "pip", "install", "--python", PYTHON]
run(pip + ["torch==2.13.0", "torchvision==0.28.0", "--index-url", "https://download.pytorch.org/whl/cu126"])
run(pip + ["-e", ".[cuda]"])
run([PYTHON, "-c", """import torch
print('KohakuMossTrainer', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (7, 5)
"""])
