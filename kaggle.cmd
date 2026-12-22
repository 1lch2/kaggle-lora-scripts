@echo off
setlocal
set PYTHONUTF8=1
call "%~dp0ensure-env.cmd" || exit /b 1
"%~dp0.venv\Scripts\python.exe" -m kaggle %*
exit /b %errorlevel%
