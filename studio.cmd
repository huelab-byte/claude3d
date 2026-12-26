@echo off
setlocal
set "PYTHONUTF8=1"
rem One command for everything. Type:  studio help
if not exist "%~dp0.venv\Scripts\python.exe" (
  if "%~1"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
    pause
    exit /b
  )
  echo Not set up yet. Run once:   powershell -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0studio\cli.py" %*
