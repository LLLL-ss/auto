@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "CLOUD_PY=E:\Python\python.exe"
if not exist "%CLOUD_PY%" set "CLOUD_PY=python.exe"
"%CLOUD_PY%" -E -s -B -X utf8 "%~dp0.\01_软件\云机管理\cloud_power.py" menu %*
set "rc=%errorlevel%"
if not "%rc%"=="0" if "%~1"=="" pause
exit /b %rc%
