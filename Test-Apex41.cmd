@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build41 -G "Visual Studio 17 2022" -A x64 || exit /b 1
cmake --build build41 --config Release --target biocompute_info biocompute_apex_v2 --parallel 4 || exit /b 1
python tools\apex41.py --build build41 %*
exit /b %errorlevel%
