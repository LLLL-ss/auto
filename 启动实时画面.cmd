@echo off
chcp 65001 >nul
rem Shortcut: runs 01_软件\启动实时画面.cmd (live camera / stream mode).
rem Usage:  double-click               -> camera 0
rem         this.cmd 1 --speed 15      -> any arguments of "python main.py live"
call "%~dp001_软件\启动实时画面.cmd" %*
