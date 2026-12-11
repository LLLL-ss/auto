@echo off
setlocal
rem Live camera mode (v0.35.0): analyse the current picture of a camera / video stream.
rem Usage:  start_live.cmd                -> camera 0
rem         start_live.cmd 1 --speed 15   -> any arguments of "python main.py live"
rem Same Python lookup as the project's start script.
set "TASK_PYTHON=python.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\python.exe" set "TASK_PYTHON=%PYTHON_HOME%\python.exe"
if exist "E:\Python\python.exe" set "TASK_PYTHON=E:\Python\python.exe"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
cd /d "%~dp0rural_av_sim"
if "%~1"=="" (
  "%TASK_PYTHON%" main.py live 0
) else (
  "%TASK_PYTHON%" main.py live %*
)
if errorlevel 1 pause
