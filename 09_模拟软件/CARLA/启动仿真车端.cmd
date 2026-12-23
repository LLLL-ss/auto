@echo off
setlocal
chcp 65001 >nul
if not defined RURALAV_CARLA_ROOT set "RURALAV_CARLA_ROOT=%~dp0..\CARLA_0.9.16"
"%RURALAV_CARLA_ROOT%\venv\Scripts\python.exe" -B "%~dp0start_simulation.py" %*
if errorlevel 1 pause
