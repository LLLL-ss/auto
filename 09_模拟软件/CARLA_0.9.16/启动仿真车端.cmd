@echo off
setlocal
chcp 65001 >nul
if not defined RURALAV_CARLA_ROOT set "RURALAV_CARLA_ROOT=%~dp0."
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
"%RURALAV_CARLA_ROOT%\venv\Scripts\python.exe" "%~dp0..\CARLA\traffic\start.py" --no-client %*
if errorlevel 1 pause
