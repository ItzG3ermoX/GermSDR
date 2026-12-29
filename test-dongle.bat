@echo off
rem Builds the Rust parts, runs the tests and checks the connected RTL-SDR.
rem Everything is written to test-dongle.log. Close other SDR programs first.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo Building and testing, this takes a few minutes...
(
  echo === BUILD rust_dsp
  powershell -NoProfile -ExecutionPolicy Bypass -File rust_dsp\build.ps1
  echo === BUILD rust_server
  powershell -NoProfile -ExecutionPolicy Bypass -File rust_server\build.ps1
  echo === PYTEST
  .venv\Scripts\python -m pytest -q tests
  echo === DONGLE
  .venv\Scripts\python -u tools\dongle_test.py
  echo === END
) > test-dongle.log 2>&1
type test-dongle.log
pause
