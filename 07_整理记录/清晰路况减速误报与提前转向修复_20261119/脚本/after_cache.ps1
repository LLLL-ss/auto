# Runs unattended once the four baseline cache jobs have finished (no polling by hand):
#   1. export 181.25-187.5 s of 29415_1 with the project's own export, source still unchanged  -> e2e_before\
#   2. final_eval.ps1 -Out final        (replays on the complete caches; CPU only)
#   3. fps_measure.ps1 -Out fps         (needs the GPU and the CPU for itself). With -AutoFps it starts by itself,
#                                        otherwise it waits for the file fps_go.flag (written by hand).
#   4. with -Notify: notify_compute_done.ps1 (window + three tones), also when the chain stops early
# Progress: chain.log, one line per step; the last line is DONE.
#   powershell -NoProfile -ExecutionPolicy Bypass -File after_cache.ps1 [-AutoFps] [-Notify]
param([int]$MaxMinutes = 180, [switch]$AutoFps, [switch]$Notify)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
$log = "$PSScriptRoot\chain.log"
function Note([string]$text) { Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} {1}" -f (Get-Date), $text) }
function Gpu { try { ((& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) -join ' ').Trim() } catch { 'n/a' } }
function Tell([switch]$Failed) {
    if (-not $Notify) { return }
    $list = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden', '-File', "$PSScriptRoot\notify_compute_done.ps1")
    if ($Failed) { $list += '-Failed' }
    Start-Process powershell.exe -ArgumentList $list
}
function CachesDone {
    # a finished job ends its log with the line "DONE <video>"
    @(Get-ChildItem "$PSScriptRoot\cache_base_*.log" | Where-Object { [string](Get-Content $_.FullName -Encoding UTF8 | Select-Object -Last 1) -match '^DONE\b' }).Count
}
function CacheRunning {
    # by command line, not by process id (ids are reused)
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*cache_all.py*' }).Count
}

Set-Content -Encoding utf8 $log ("{0:HH:mm:ss} waiting for the four cache jobs" -f (Get-Date))
$deadline = (Get-Date).AddMinutes($MaxMinutes)
$seen = -1
while (((CachesDone) -lt 4 -or (CacheRunning) -gt 0) -and (Get-Date) -lt $deadline) {
    $now = CachesDone
    if ($now -ne $seen) { Note "cache jobs finished: $now, running: $(CacheRunning)"; $seen = $now }
    if ((CacheRunning) -eq 0 -and (CachesDone) -lt 4) {
        Start-Sleep -Seconds 20            # a job writes DONE just before it exits; look twice
        if ((CacheRunning) -eq 0 -and (CachesDone) -lt 4) { Note 'A_CACHE_JOB_STOPPED_WITHOUT_DONE'; break }
    }
    Start-Sleep -Seconds 10
}
if ((CachesDone) -lt 4) { Note "CACHES_INCOMPLETE finished $(CachesDone) of 4"; Tell -Failed; exit 1 }
Note 'CACHES_DONE'
Start-Sleep -Seconds 8

Note ("E2E_BEFORE_START gpu " + (Gpu))
cmd /c "E:\Python\python.exe -X utf8 e2e_export.py --out e2e_before --start 181.25 --end 187.5 > e2e_before.txt 2>&1"
Note "E2E_BEFORE_DONE exit $LASTEXITCODE"

powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\final_eval.ps1" -Out final
cmd /c "E:\Python\python.exe -X utf8 doc_tables.py --dir final > final\doc_tables.txt 2>&1"
Note "FINAL_DONE tables exit $LASTEXITCODE"

if (-not $AutoFps) {
    $deadline = (Get-Date).AddMinutes(180)
    while (-not (Test-Path "$PSScriptRoot\fps_go.flag") -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 5 }
    if (-not (Test-Path "$PSScriptRoot\fps_go.flag")) { Note 'NO_FLAG'; Tell -Failed; exit 1 }
}
Note ("FPS_START gpu " + (Gpu))
powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\fps_measure.ps1" -Out fps
Note ("FPS_END gpu " + (Gpu))
Note 'DONE'
Tell
