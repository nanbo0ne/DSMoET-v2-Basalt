@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if defined VSCMD_VER goto toolchain
set "FINDVS=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%FINDVS%" goto needsvs
pushd "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer" || exit /b 1
for /f "tokens=*" %%i in ('vswhere.exe -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VSROOT=%%i"
popd
if not exist "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" goto needsvs
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
:toolchain
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
where nvcc.exe >nul 2>nul || goto needscuda
where cl.exe >nul 2>nul || goto needsvs
nvcc.exe --version || exit /b 1
if not exist ".build\" mkdir .build || exit /b 1
cd .build || exit /b 1
set "INC=-I../engine/include -I../engine/src/kernels/cuda"
set "CC=nvcc.exe -O3 -arch=sm_120 -std=c++20 %INC% -Xcompiler /utf-8 -c"
%CC% ../engine/src/kernels/cuda/router.cu ../engine/src/kernels/cuda/mhc.cu || exit /b 1
%CC% ../engine/src/kernels/cuda/row_norm.cu ../engine/src/platform/throw.cpp || exit /b 1
%CC% ../engine/src/kernels/cuda/native_bf16.cu ../engine/src/platform/log.cpp || exit /b 1
cl.exe /nologo /MT /arch:AVX2 /openmp /O2 /std:c++20 /c ../native/r_stream.cpp || exit /b 1
nvcc.exe -O3 -gencode=arch=compute_120a,code=sm_120a -std=c++20 %INC% -Xcompiler /utf-8 -Xcompiler /Zc:preprocessor --shared ../native/small4.cu ../engine/src/core/pdl.cpp r_stream.obj native_bf16.obj row_norm.obj router.obj mhc.obj throw.obj log.obj -o small4.dll || exit /b 1
nvcc.exe -O3 -arch=sm_120 -std=c++17 %INC% -Xcompiler /utf-8 --shared ../native/encode.cu -o encode.dll || exit /b 1
cl.exe /nologo /MT /LD /O2 ../native/pack.c /Fe:pack.dll || exit /b 1
for %%i in (small4 encode pack) do copy /B /Y "%%i.dll" "..\Fidelity\%%i.dll" >nul || exit /b 1
echo Built native Windows x64 modules for SM 120a.
exit /b 0
:needsvs
echo Install Visual Studio 2022 Build Tools with Desktop development with C++ and an x64 Windows SDK.
exit /b 1
:needscuda
echo Install the CUDA Toolkit 13.2 and set CUDA_PATH to its installation root.
exit /b 1
