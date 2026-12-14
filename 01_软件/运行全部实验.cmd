@echo off
setlocal
set "TASK_PYTHON=python.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\python.exe" set "TASK_PYTHON=%PYTHON_HOME%\python.exe"
if exist "E:\Python\python.exe" set "TASK_PYTHON=E:\Python\python.exe"
"%TASK_PYTHON%" "%~dp0..\launch.py" --reproduce %*
pause
