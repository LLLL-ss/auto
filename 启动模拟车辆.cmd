@echo off
setlocal
rem Protocol-level stand-in vehicle for bench tests: registers with a local yunweb relay (127.0.0.1:8080)
rem as AutoID:255 and also listens on UDP 8002. Close this window or press Ctrl+C to stop.
set "TASK_PYTHON=python.exe"
if defined PYTHON_HOME if exist "%PYTHON_HOME%\python.exe" set "TASK_PYTHON=%PYTHON_HOME%\python.exe"
if exist "E:\Python\python.exe" set "TASK_PYTHON=E:\Python\python.exe"
"%TASK_PYTHON%" "%~dp0launch.py" --sim-vehicle %*
pause
