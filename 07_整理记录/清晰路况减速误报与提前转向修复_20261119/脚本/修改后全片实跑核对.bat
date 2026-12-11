@echo off
rem Runs the changed software over the four full recordings (CSV only) and compares every frame with the
rem replay results in final\. Takes about 2-3 hours and needs the GPU; close the analysis software first.
rem Result: D:\codex_paper\output\clear-road-20261119\full_after\check.txt (progress.log ends with DONE).
echo Full run of the changed software on the four recordings (about 2-3 hours, GPU).
echo Progress: D:\codex_paper\output\clear-road-20261119\full_after\progress.log
powershell -NoProfile -ExecutionPolicy Bypass -File "D:\codex_paper\output\clear-road-20261119\full_run_after.ps1"
echo.
echo Finished. Result: D:\codex_paper\output\clear-road-20261119\full_after\check.txt
pause
