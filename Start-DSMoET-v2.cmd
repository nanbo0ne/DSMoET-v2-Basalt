@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "TOKENIZERS_PARALLELISM=false"
title DSMoET v2 - Basalt - DeepSeek V4 Flash Preview
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -u "WebUI\server.py" %*
) else if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
  "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -B -u "WebUI\server.py" %*
) else (
  python.exe -B -u "WebUI\server.py" %*
)
if errorlevel 1 (
  echo.
  echo Startup failed. Read the error above. See README for prerequisites.
  if "%~1"=="" pause
  exit /b 1
)
exit /b 0

