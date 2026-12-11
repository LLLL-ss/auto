# Turn indication right after a jump, before / after (seek_eval.py). Results: <Out>\seek_base.txt, seek_cand.txt.
param([string]$Out = "seek", [string]$Steer = "final\steer_base.pkl", [int]$Limit = 0)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out 'seek_progress.log'
Set-Content $log ((Get-Date -Format 'HH:mm:ss') + ' start')
foreach ($name in 'base', 'cand') {
    cmd /c "E:\Python\python.exe -X utf8 seek_eval.py --cache cache_base --app tree\$name --steer $Steer --limit $Limit --list 6 > $Out\seek_$name.txt 2>&1"
    Add-Content $log ((Get-Date -Format 'HH:mm:ss') + " $name exit $LASTEXITCODE")
}
Add-Content $log 'DONE'
