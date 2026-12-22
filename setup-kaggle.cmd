@echo off
setlocal
set PYTHONUTF8=1
call "%~dp0ensure-env.cmd" || goto failed
"%~dp0.venv\Scripts\python.exe" "%~dp0setup_kaggle.py" %*
if errorlevel 1 goto failed
if "%~1"=="" pause
exit /b 0
:failed
if "%~1"=="" pause
exit /b 1
