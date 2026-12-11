# The software's own export from a start frame at which the unmodified software reproduces the reported
# screenshot after a jump (cold starts 2863..2875, see seek_real\project_before.txt): frames 2869..2917 of
# 29415_1, first with the unmodified source copy (tree\base), then with the project code as it is on disk.
#   powershell -NoProfile -ExecutionPolicy Bypass -File jump_export.ps1
# Progress: jump_export.log, last line DONE. Output: e2e_jump_before\, e2e_jump_after\ and the two .txt files.
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
$log = 'jump_export.log'
# start second = 2869 / 15.995431779267037 (the frame rate of the file) = 179.3637
cmd /c "E:\Python\python.exe -X utf8 e2e_export.py --out e2e_jump_before --app tree\base --start 179.3637 --end 182.4 --frames 2907 2915 > e2e_jump_before.txt 2>&1"
Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} before exit {1}" -f (Get-Date), $LASTEXITCODE)
cmd /c "E:\Python\python.exe -X utf8 e2e_export.py --out e2e_jump_after --start 179.3637 --end 182.4 --frames 2907 2915 > e2e_jump_after.txt 2>&1"
Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} after exit {1}" -f (Get-Date), $LASTEXITCODE)
Add-Content -Encoding utf8 $log 'DONE'
