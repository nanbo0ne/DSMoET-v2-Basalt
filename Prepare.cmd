@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
title DSMoET v2 - Prepare and verify original DeepSeek V4 Flash
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONOPTIMIZE="
set "PYTHONPATH="
set "PYTHONHOME="
set "TOKENIZERS_PARALLELISM=false"
set "DSMOET_MODEL="
set "VENV=.venv\Scripts\python.exe"
if not exist "%VENV%" goto setup
if not exist "Fidelity\small4.dll" goto setup
if not exist "Fidelity\pack.dll" goto setup
if not exist "Fidelity\encode.dll" goto setup
"%VENV%" -I -B tools\verify_source.py || goto failed
"%VENV%" -B tools\preflight.py --native || goto setup
goto convert
:setup
call Setup.cmd || goto failed
:convert
"%VENV%" -B -u tools\prepare.py %*
if errorlevel 1 goto failed
if not defined DSMOET_NO_PAUSE pause
exit /b 0
:failed
echo.
echo Preparation failed. Check the first error above. The previous selection is unchanged.
if not defined DSMOET_NO_PAUSE pause
exit /b 1
