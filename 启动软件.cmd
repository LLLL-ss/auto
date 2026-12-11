@echo off
setlocal
rem Run the source application with the installed Python environment.
set "TASK_PYTHON=pythonw.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\pythonw.exe" set "TASK_PYTHON=%PYTHON_HOME%\pythonw.exe"
if exist "E:\Python\pythonw.exe" set "TASK_PYTHON=E:\Python\pythonw.exe"
start "" "%TASK_PYTHON%" "%~dp0launch.py" %*
