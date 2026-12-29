@echo off
rem BioCompute DX11 "Project Fermi" one-command hardware validation for the GTX 570 node.
rem   Test-DX11-Fermi.cmd              full run: validation, memory, tuning, Fermi suite, 30 min stability
rem   Test-DX11-Fermi.cmd -Quick       quick suite and 5 minute stability
rem   Test-DX11-Fermi.cmd -SkipStress  everything except the stability run
rem Uses only biocompute_backend.exe from this package (Direct3D 11): no Python, Vulkan or CUDA.
rem Nothing here changes clocks, voltages, fans, power limits, firmware or drivers.
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run_fermi_hardware_tests.ps1" %*
exit /b %errorlevel%
