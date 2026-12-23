@echo off
setlocal
chcp 65001 >nul
set "TASK_PYTHON=python.exe"
if exist "E:\Python\python.exe" set "TASK_PYTHON=E:\Python\python.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\python.exe" set "TASK_PYTHON=%PYTHON_HOME%\python.exe"
set "CLIENT_DIR=%~dp0..\..\01_软件\rural_av_sim"
cd /d "%CLIENT_DIR%" || exit /b 1
"%TASK_PYTHON%" -B main.py live "http://127.0.0.1:18080/video" --no-record --config "%~dp0client_vision.yaml"
if errorlevel 1 pause
