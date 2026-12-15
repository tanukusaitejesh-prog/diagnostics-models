@echo off
rem Double-click to stop the five model servers.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -Stop
pause
