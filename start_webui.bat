@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set PYTHONUTF8=1
call ensure-env.cmd || goto failed
".venv\Scripts\python.exe" setup_kaggle.py || goto failed
".venv\Scripts\python.exe" webui.py --open
if errorlevel 1 goto failed
exit /b 0
:failed
pause
exit /b 1
