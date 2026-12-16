@echo off
rem Double-click to stop the six model servers.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -Stop
pause
