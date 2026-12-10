@echo off
REM ============================================================================
REM  Build every step of the CUDA ray tracing course.
REM
REM  You need the CUDA toolkit + MSVC (Visual Studio 2022 or the free
REM  "Build Tools for Visual Studio 2022" with the C++ workload).
REM
REM  This script finds vcvars64.bat for you, so it works in ANY shell.
REM  (If you use the "x64 Native Tools Command Prompt", plain nvcc works.)
REM ============================================================================

setlocal enabledelayedexpansion

REM --- locate Visual Studio's vcvars64.bat -----------------------------------
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
)
if not defined VSROOT set "VSROOT=C:\Program Files\Microsoft Visual Studio\2022\Community"
set "VCVARS=%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"

if not exist "%VCVARS%" (
    echo Could not find MSVC ^(vcvars64.bat^). Install "Build Tools for
    echo Visual Studio 2022" with the "Desktop development with C++" workload:
    echo   https://visualstudio.microsoft.com/downloads/
    exit /b 1
)

echo Using MSVC from: %VCVARS%
call "%VCVARS%" >nul
if errorlevel 1 exit /b 1

REM --- target architecture: RTX 20xx = sm_75. Change for other cards --------
REM --- (RTX 30xx: sm_86, RTX 40xx: sm_89, RTX 50xx: sm_120, any: native) ----
set ARCH=sm_75

nvcc -O3 -arch=%ARCH% -o 01_first_light.exe      01_first_light.cu
if errorlevel 1 exit /b 1
nvcc -O3 -arch=%ARCH% -o 02_sphere_normal.exe    02_sphere_normal.cu
if errorlevel 1 exit /b 1
nvcc -O3 -arch=%ARCH% -o 03_progressive_paths.exe 03_progressive_paths.cu
if errorlevel 1 exit /b 1
nvcc -O3 -arch=%ARCH% -o 04_full_scene.exe       04_full_scene.cu
if errorlevel 1 exit /b 1
nvcc -O3 -arch=%ARCH% -o 05_bvh.exe              05_bvh.cu
if errorlevel 1 exit /b 1

echo.
echo All five steps built. Try:
echo   01_first_light.exe
echo   02_sphere_normal.exe
echo   03_progressive_paths.exe 512
echo   04_full_scene.exe 800 450 200
echo   05_bvh.exe 800 450 100     ^<-- prints the BVH vs brute-force speedup
echo.
echo View .ppm output with IrfanView/GIMP, or:
echo   python ..\tools\ppm_to_png.py out04.ppm
