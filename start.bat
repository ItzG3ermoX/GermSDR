@echo off
rem Starts GermSDR and opens it in the browser. Stop it with Ctrl+C.
cd /d "%~dp0"
rem 8080 is often taken (Steam uses it), so use another port.
if not defined SDR_PORT set SDR_PORT=8090
if not defined SDR_SOURCE set SDR_SOURCE=auto
echo Updating the DSP library...
powershell -NoProfile -ExecutionPolicy Bypass -File rust_dsp\build.ps1
if errorlevel 1 echo DSP build failed, GermSDR may use the slower Python version.
echo.
echo GermSDR: http://localhost:%SDR_PORT%   (stop with Ctrl+C)
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep 4; Start-Process 'http://localhost:%SDR_PORT%'"
.venv\Scripts\python -m backend.main
pause
