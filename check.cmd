@echo off
rem Double-click to check that each model gives the expected result for its sample. Start the servers first.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0check.ps1"
pause
