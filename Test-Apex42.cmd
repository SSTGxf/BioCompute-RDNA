@echo off
rem Apex Tech V4.2 "Project Phoenix" one-command hardware test.
rem   Test-Apex42.cmd --quick | --model 54 --steps 100 | --model 147 --steps 100 | --dual --steps 100
rem                   --tune standard | --full | --regression | --probe
rem Uses prebuilt binaries when run from the packaged folder; otherwise builds from source
rem (Visual Studio 2022 C++ tools, CMake 3.24+, Vulkan SDK with glslc, Python 3.9+).
rem Nothing here changes clocks, voltages, fans, power limits, firmware or drivers.
setlocal
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3.9+ is required on PATH & exit /b 1)
if exist "%~dp0biocompute_apex_v2.exe" (
  set "APEX42_BUILD=%~dp0."
) else (
  cmake -S . -B build42 -G "Visual Studio 17 2022" -A x64 || exit /b 1
  cmake --build build42 --config Release --parallel 4 || exit /b 1
  set "APEX42_BUILD=build42"
)
python tools\apex42.py --build "%APEX42_BUILD%" %*
exit /b %errorlevel%
