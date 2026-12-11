@echo off
rem 车载服务端（Windows 10 企业版 / 11）。双击运行；加 --sim 为模拟车辆。
rem 找 Python 的顺序：本目录 python\ → py -3 → PATH 里的 python，每个都要真正能运行、版本不低于 3.8 才用。
rem 都没有时，把随附的 vendor\python-3.12.10-embed-win32.zip（官方免安装版，32 位，Win10 32/64 位都能用）
rem 解压到本目录 python\：不需要管理员权限、不需要联网，只在第一次启动时做一次。
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title 车载服务端
set "PYZIP=vendor\python-3.12.10-embed-win32.zip"
set "PY="

call :try python\python.exe
if defined PY goto run
call :try py -3
if defined PY goto run
call :try python
if defined PY goto run

if not exist "%PYZIP%" goto nozip
echo.
echo  没有找到可用的 Python，正在把随附的 Python 解压到本目录 python 文件夹……
echo  只在第一次启动时做一次，不需要联网，大约 10 秒。
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; Expand-Archive -LiteralPath '%PYZIP%' -DestinationPath 'python' -Force" >nul 2>nul
call :try python\python.exe
if defined PY goto installed
rem PowerShell 被禁用时改用 Win10 自带的 tar（1803 及以后都有）
if not exist python mkdir python
"%SystemRoot%\System32\tar.exe" -xf "%PYZIP%" -C python >nul 2>nul
call :try python\python.exe
if defined PY goto installed
echo.
echo  解压失败。请手动把 %PYZIP% 解压到本目录下的 python 文件夹
echo  （解压后 python.exe 应直接在 python 文件夹里），再双击本文件启动。
echo.
pause
exit /b 1

:installed
echo  Python 已就绪：%~dp0python
echo.
goto run

:nozip
echo.
echo  没有找到 Python，也没有找到随附的 %PYZIP%。
echo  请把完整的服务端文件夹（含 vendor 文件夹）拷到车载电脑；
echo  或者安装 Python 3.8 或更高版本，安装时勾选 Add Python to PATH。
echo.
pause
exit /b 1

:run
%PY% run.py %*
if errorlevel 1 pause
exit /b

rem ---- 子程序：%* 能真正运行、版本不低于 3.8 时记为 PY。
rem Win10 的 PATH 里有“应用商店”的假 python.exe（只会打开商店），所以不能只看文件在不在。
:try
%* -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=%*"
exit /b 0
