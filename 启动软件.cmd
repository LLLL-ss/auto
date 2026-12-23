@echo off
setlocal
chcp 65001 >nul
if "%~1"=="--carla" goto console
if "%~1"=="--info" goto console
if "%~1"=="--help" goto console
set "TASK_PYTHON=pythonw.exe"
if exist "E:\Python\pythonw.exe" set "TASK_PYTHON=E:\Python\pythonw.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\pythonw.exe" set "TASK_PYTHON=%PYTHON_HOME%\pythonw.exe"
if "%~1"=="" (
    start "" "%TASK_PYTHON%" -B "%~dp0launch.py" --menu
) else (
    start "" "%TASK_PYTHON%" -B "%~dp0launch.py" %*
)
exit /b %errorlevel%

:console
set "TASK_PYTHON=python.exe"
if exist "E:\Python\python.exe" set "TASK_PYTHON=E:\Python\python.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\python.exe" set "TASK_PYTHON=%PYTHON_HOME%\python.exe"
"%TASK_PYTHON%" -B "%~dp0launch.py" %*
exit /b %errorlevel%
