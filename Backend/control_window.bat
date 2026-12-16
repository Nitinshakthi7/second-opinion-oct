@echo off
cd /d "%~dp0"
if not defined DEVICE_LABEL set DEVICE_LABEL=RTX3050-laptop
python -m src.control %*
if errorlevel 1 pause
