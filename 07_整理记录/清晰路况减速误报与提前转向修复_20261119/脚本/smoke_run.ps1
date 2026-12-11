# Short trial of the steps of after_cache.ps1 that had never actually run (the GPU was busy):
# gui_bench.py as fps_measure.ps1 calls it, fps_report.py, and e2e_export.py. A few frames each; results in .\smoke.
#   powershell -NoProfile -ExecutionPolicy Bypass -File smoke_run.ps1
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force smoke | Out-Null
$log = "$PSScriptRoot\smoke\progress.log"
Set-Content -Encoding utf8 $log ("{0:HH:mm:ss} start" -f (Get-Date))
function Run([string]$name, [string]$rest) {
    cmd /c "E:\Python\python.exe -X utf8 $rest > smoke\$name.log 2>&1"
    Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} {1} exit {2}" -f (Get-Date), $name, $LASTEXITCODE)
}
Run 'a_base_r1' 'gui_bench.py --video 29415_1 --start 2800 --app tree\base --frames 8 --out smoke\a_base_r1.json'
Run 'a_cand_r1' 'gui_bench.py --video 29415_1 --start 2800 --app tree\cand --frames 8 --out smoke\a_cand_r1.json'
Run 'a_off_r1' 'gui_bench.py --video 29415_1 --start 2800 --app tree\cand --set frontend_motion=false --set segmentation.refinement.lookahead_frames=0 --frames 8 --out smoke\a_off_r1.json'
Run 'report' 'fps_report.py smoke'
Run 'e2e' 'e2e_export.py --out smoke\e2e --start 181.25 --end 181.75 --frames 2901 2905'
Add-Content -Encoding utf8 $log 'DONE'
