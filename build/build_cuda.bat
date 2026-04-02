@echo off
REM ============================================================
REM  BUILD solver with CUDA 13.2
REM  Output: build\solver_fast.exe
REM ============================================================
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" amd64 >nul 2>&1
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2
set PATH=%CUDA_PATH%\bin;%PATH%

echo ============================================================
echo  CUDA 13.2 Build — Bolero ECDLP Solver
echo  Output: build\solver_fast.exe
echo ============================================================
echo.
echo CUDA version:
nvcc --version
echo.

set SRCDIR=%~dp0..\src
set OUTDIR=%~dp0

echo Compiling solver MULTI-GPU with CUDA 13.2 (sm_86 + sm_89 + sm_120 + PTX fallback)...
nvcc ^
  -gencode arch=compute_86,code=sm_86 ^
  -gencode arch=compute_89,code=sm_89 ^
  -gencode arch=compute_120,code=sm_120 ^
  -gencode arch=compute_86,code=compute_86 ^
  --expt-relaxed-constexpr -O3 --use_fast_math --ptxas-options=-v ^
  -I%SRCDIR% ^
  %SRCDIR%\solver_fast.cu ^
  -o %OUTDIR%\solver_fast.exe -lwinhttp
if errorlevel 1 (
    echo.
    echo BUILD FAILED
) else (
    echo.
    echo BUILD OK — solver_fast.exe
    echo.
    echo File size:
    for %%F in (%OUTDIR%\solver_fast.exe) do echo   %%~zF bytes
)
