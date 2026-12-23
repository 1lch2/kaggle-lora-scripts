# The original PyTorch wheel depends on its CUDA libraries even for CPU preprocessing.
subprocess.run([sys.executable, "-u", str(BASE / "backend.py"), "probe"], check=True, timeout=180)
restore()
run([PYTHON, "-c", "import torch, transformers; print(torch.__version__, transformers.__version__)"])
