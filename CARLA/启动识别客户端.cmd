@echo off
setlocal
chcp 65001 >nul
set "TASK_PYTHON=python.exe"
if exist "E:\Python\python.exe" set "TASK_PYTHON=E:\Python\python.exe"
set "CLIENT_DIR=%~dp0..\01_软件\rural_av_sim"
cd /d "%CLIENT_DIR%"
"%TASK_PYTHON%" main.py live "http://127.0.0.1:18080/video" --speed 0 --no-record --config "%~dp0client_carla.yaml"
if errorlevel 1 pause
