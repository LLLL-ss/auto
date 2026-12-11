# Full test suite of a source tree in the background.
#   powershell -NoProfile -ExecutionPolicy Bypass -File pytest_full.ps1 -Root tree\cand -Log pytest_cand_full.txt
# The log ends with a line DONE.
param([string]$Root = 'tree\cand', [string]$Log = 'pytest_cand_full.txt')
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$here = $PSScriptRoot
$target = Join-Path $here $Log
if (-not [IO.Path]::IsPathRooted($Root)) { $Root = Join-Path $here $Root }
Set-Location $Root
cmd /c "E:\Python\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider > `"$target`" 2>&1"
Add-Content -Encoding utf8 $target ("exit $LASTEXITCODE")
Add-Content -Encoding utf8 $target 'DONE'
