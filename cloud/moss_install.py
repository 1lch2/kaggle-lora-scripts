"""Private, disposable KohakuMossTrainer install for a single Kaggle T4."""


REV = "78416a26f947ea075feb1c4d48db5f069d515c02"
BASE = Path("/tmp") / ("moss-" + REV[:12])
BASE.mkdir(mode=0o700, exist_ok=True)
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


venv = BASE / "venv"
PYTHON = str(venv / "bin/python")
ENV["PATH"] = str(venv / "bin") + os.pathsep + ENV["PATH"]

# Install online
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
run([uv, "venv", "--python", "3.12", str(venv)])
pip = [uv, "pip", "install", "--python", PYTHON]
run(pip + ["torch==2.13.0", "torchvision==0.28.0", "--index-url", "https://download.pytorch.org/whl/cu126"])
run(pip + ["-e", ".[cuda]"])

# Verify T4
print(subprocess.check_output(["nvidia-smi"], text=True), flush=True)
run([PYTHON, "-c", """import torch
print('KohakuMossTrainer', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (7, 5)
"""])
