@echo off
setlocal
chcp 65001 >nul
rem Open camera 0 or pass arguments to main.py live.
set "TASK_PYTHON=python.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\python.exe" set "TASK_PYTHON=%PYTHON_HOME%\python.exe"
if exist "E:\Python\python.exe" set "TASK_PYTHON=E:\Python\python.exe"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
cd /d "%~dp001_软件\rural_av_sim" || exit /b 1
if "%~1"=="" (
  "%TASK_PYTHON%" main.py live 0
) else (
  "%TASK_PYTHON%" main.py live %*
)
if errorlevel 1 pause
