@echo off
setlocal
cd /d "%~dp0" || exit /b 1
where uv.exe >nul 2>&1
if errorlevel 1 (
  echo Install uv from https://docs.astral.sh/uv/getting-started/installation/ and reopen the terminal.
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  uv venv --python 3.13 .venv || exit /b 1
)
uv pip install --python .venv\Scripts\python.exe -r requirements-cli.txt
exit /b %errorlevel%
