# Cold starts of the real pipeline at frames 2850..2906 of 29415_1 (see real_seek_scan.py), first with the project
# code as it is on disk, then with the candidate tree. Waits for final_bench.ps1 to finish (one GPU job at a time).
#   powershell -NoProfile -ExecutionPolicy Bypass -File real_seek.ps1 [-Out seek_real] [-Project project_before]
param([string]$Out = 'seek_real', [string]$Project = 'project_before')
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$log = "$Out\progress.log"
Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} waiting" -f (Get-Date))
while (-not (Select-String -Path fps3\progress.log -Pattern '^DONE$' -Quiet)) { Start-Sleep -Seconds 5 }
foreach ($job in @(@($Project, ''), @('candidate', '--app tree\cand'))) {
    if (-not $job[0]) { continue }
    cmd /c "E:\Python\python.exe -X utf8 real_seek_scan.py --out $Out\$($job[0]).txt $($job[1]) > $Out\$($job[0]).log 2>&1"
    Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} {1} exit {2}" -f (Get-Date), $job[0], $LASTEXITCODE)
}
Add-Content -Encoding utf8 $log 'DONE'
