@echo off
rem Double-click once on a new laptop: installs everything the five models need (see setup.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
pause
