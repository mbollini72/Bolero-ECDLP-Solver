@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" amd64 >nul 2>&1

set SRCDIR=%~dp0..\src
set TESTDIR=%~dp0

echo ========================================
echo  Building ALL unit tests
echo ========================================

echo.
echo [1/2] Compiling test_dp_buffer.c...
cl /nologo /O2 /W3 /WX /D_CRT_SECURE_NO_WARNINGS %TESTDIR%test_dp_buffer.c /Fe:%TESTDIR%test_dp_buffer.exe
if errorlevel 1 (
    echo BUILD FAILED: test_dp_buffer
    exit /b 1
)

echo.
echo [2/2] Compiling test_solver_core.c...
cl /nologo /O2 /W3 /WX /D_CRT_SECURE_NO_WARNINGS /I %SRCDIR% %TESTDIR%test_solver_core.c /Fe:%TESTDIR%test_solver_core.exe
if errorlevel 1 (
    echo BUILD FAILED: test_solver_core
    exit /b 1
)

echo.
echo ========================================
echo  Running test_dp_buffer
echo ========================================
echo.
%TESTDIR%test_dp_buffer.exe
if errorlevel 1 (
    echo.
    echo *** test_dp_buffer FAILED ***
    exit /b 1
)

echo.
echo ========================================
echo  Running test_solver_core
echo ========================================
echo.
%TESTDIR%test_solver_core.exe
if errorlevel 1 (
    echo.
    echo *** test_solver_core FAILED ***
    exit /b 1
)

echo.
echo ========================================
echo  ALL TESTS PASSED
echo ========================================
