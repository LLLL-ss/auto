@echo off
setlocal
chcp 65001 >nul
rem Compatibility shortcut to the standard camera mode.
call "%~dp0..\..\启动软件.cmd" --carla --live-vision %*
exit /b %errorlevel%
