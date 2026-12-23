@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "TASK_PYTHON=python.exe"
if exist "E:\Python\python.exe" set "TASK_PYTHON=E:\Python\python.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\python.exe" set "TASK_PYTHON=%PYTHON_HOME%\python.exe"
"%TASK_PYTHON%" prepare_python_api.py
if errorlevel 1 pause
