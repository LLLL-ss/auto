@echo off
setlocal
chcp 65001 >nul
set "RURALAV_CARLA_ROOT=E:\CARLA_0.9.16"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
"%RURALAV_CARLA_ROOT%\venv\Scripts\python.exe" "%~dp0..\..\CARLA\traffic\start.py" --no-client %*
if errorlevel 1 pause
