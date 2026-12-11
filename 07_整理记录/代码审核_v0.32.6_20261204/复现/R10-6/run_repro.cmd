@echo off
chcp 936 >nul
call "%~dp0fast_copy.cmd"
echo rc936=%errorlevel%
chcp 65001 >nul
call "%~dp0fast_copy.cmd"
echo rc65001=%errorlevel%
chcp 936 >nul
