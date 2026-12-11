# After the early B2 inference was withdrawn (edits\14_withdraw_refiner_lookahead.json): the final candidate on the
# three windows of fps_ablation.ps1 (its results must equal the earlier runs frame by frame, see final_digest_check.py),
# then the exports from five start frames with the project code as it is on disk (seek_export.ps1).
#   powershell -NoProfile -ExecutionPolicy Bypass -File final_bench.ps1 [-Out fps3] [-Frames 320] [-Seek seek_e2e_before]
param([string]$Out = 'fps3', [int]$Frames = 320, [string]$Seek = 'seek_e2e_before')
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$log = "$Out\progress.log"
Set-Content -Encoding utf8 $log ("{0:HH:mm:ss} start" -f (Get-Date))
$windows = [ordered]@{
    'a' = '--video 29415_1 --start 2800'
    'b' = '--video 29729_1 --start 5200'
    'd' = '--video 29415_2 --start 2000'
}
foreach ($w in $windows.Keys) {
    $name = "${w}_final_r1"
    cmd /c "E:\Python\python.exe -X utf8 gui_bench.py $($windows[$w]) --app tree\cand --frames $Frames --out $Out\$name.json > $Out\$name.log 2>&1"
    $code = $LASTEXITCODE
    $line = Select-String -Path "$Out\$name.log" -Pattern 'frames per second' | Select-Object -Last 1
    Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} {1} exit {2} {3}" -f (Get-Date), $name, $code, $(if ($line) { $line.Line.Trim() } else { '' }))
}
Add-Content -Encoding utf8 $log 'BENCH_DONE'
if ($Seek) { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'seek_export.ps1') -Out $Seek }
Add-Content -Encoding utf8 $log 'DONE'
