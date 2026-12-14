@echo off
setlocal
chcp 65001 >nul
rem One-click CARLA 0.9.16 + CARLA AT server + local live-analysis client.
call "%~dp009_模拟软件\CARLA_0.9.16\启动仿真车端.cmd" --with-client --offscreen %*
exit /b %errorlevel%
