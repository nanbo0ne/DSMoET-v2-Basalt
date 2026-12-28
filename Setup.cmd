@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONOPTIMIZE="
set "PYTHONPATH="
set "PYTHONHOME="
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_NO_INPUT=1"
set "VENV=.venv\Scripts\python.exe"
if exist "%VENV%" goto packages
py.exe -3.13 -c "import sys; assert sys.maxsize>2**32" >nul 2>nul
if not errorlevel 1 (
  py.exe -3.13 -m venv .venv || exit /b 1
  goto packages
)
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
  "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -m venv .venv || exit /b 1
  goto packages
)
python.exe -c "import sys; assert sys.version_info[:2]==(3,13) and sys.maxsize>2**32" >nul 2>nul || goto missing
python.exe -m venv .venv || exit /b 1
:packages
"%VENV%" -c "import sys,sysconfig; assert sys.version_info[:2]==(3,13) and sysconfig.get_platform()=='win-amd64'" || goto missing
"%VENV%" -I -B tools\verify_source.py || exit /b 1
if defined DSMOET_WHEELS (
  "%VENV%" -m pip install --no-index --find-links "%DSMOET_WHEELS%" --only-binary=:all: --require-hashes -r requirements.txt || exit /b 1
) else (
  "%VENV%" -m pip install --only-binary=:all: --require-hashes -r requirements.txt || exit /b 1
)
"%VENV%" -m pip check || exit /b 1
"%VENV%" -B tools\preflight.py || exit /b 1
if /i "%~1"=="--python-only" exit /b 0
call Build.cmd || exit /b 1
"%VENV%" -B tools\preflight.py --native || exit /b 1
echo Setup complete. Next, drag the downloaded Preview model folder onto Prepare.cmd.
exit /b 0
:missing
echo CPython 3.13 x64 with pip and venv is required. See README.md.
exit /b 1
