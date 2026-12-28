@echo off
rem Apex Tech V4.3 "Project Supernova" one-command hardware test.
rem   Test-Supernova.cmd --quick | --model 54 --steps 100 | --model 147 --steps 100 | --dual --steps 100
rem                   --tune standard | --full | --regression | --probe
rem Uses prebuilt binaries when run from the packaged folder; otherwise builds from source
rem (Visual Studio 2022 C++ tools, CMake 3.24+, Vulkan SDK with glslc, Python 3.9+).
rem Nothing here changes clocks, voltages, fans, power limits, firmware or drivers.
setlocal
cd /d "%~dp0"
if /I "%~1"=="--cpu" goto cpu
if /I "%~1"=="--ui" goto ui
where python >nul 2>nul || (echo Python 3.9+ is required on PATH & exit /b 1)
if exist "%~dp0biocompute_apex_v2.exe" (
  set "APEX43_BUILD=%~dp0."
) else (
  cmake -S . -B build43 -G "Visual Studio 17 2022" -A x64 || exit /b 1
  cmake --build build43 --config Release --parallel 4 || exit /b 1
  set "APEX43_BUILD=build43"
)
python tools\apex42.py --build "%APEX43_BUILD%" --supernova %*
exit /b %errorlevel%

:cpu
if exist "zero_test.exe" goto run_cpu
cmake -S . -B build43cpu -G "Visual Studio 17 2022" -A x64 -DSUPERNOVA_CPU_ONLY=ON || exit /b 1
cmake --build build43cpu --config Release --target zero_test || exit /b 1
build43cpu\Release\zero_test.exe
exit /b %errorlevel%
:run_cpu
zero_test.exe
exit /b %errorlevel%
:ui
if exist "BioCompute-Control-Center.exe" (
  start "" "BioCompute-Control-Center.exe"
  exit /b 0
)
python tools\control_center.py
exit /b %errorlevel%
