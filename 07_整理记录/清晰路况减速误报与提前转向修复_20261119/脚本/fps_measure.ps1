# Real frames per second of the GUI playback loop (networks, drawing, QImage conversion), before and after.
# Run only while nothing else uses the GPU.
#   powershell -NoProfile -ExecutionPolicy Bypass -File fps_measure.ps1 [-Out fps] [-Frames 320]
# base : source before the changes            (tree\base)
# cand : changed source, default settings     (tree\cand)
# off  : changed source with the two speed changes switched off (frontend_motion=false, lookahead_frames=0);
#        its results must equal those of cand frame by frame (fps_report.py compares the digests).
param([string]$Out = 'fps', [int]$Frames = 320)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
Set-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} start" -f (Get-Date))

$windows = [ordered]@{
    'a' = '--video 29415_1 --start 2800'
    'b' = '--video 29729_1 --start 5200'
    'c' = '--video 29729_2 --start 4600'
    'd' = '--video 29415_2 --start 2000'
}
$variants = [ordered]@{
    'base' = '--app tree\base'
    'cand' = '--app tree\cand'
    'off'  = '--app tree\cand --set frontend_motion=false --set segmentation.refinement.lookahead_frames=0'
}

function Bench([string]$name, [string]$rest) {
    cmd /c "E:\Python\python.exe -X utf8 gui_bench.py $rest --frames $Frames --out $Out\$name.json > $Out\$name.log 2>&1"
    $line = Select-String -Path "$Out\$name.log" -Pattern 'frames per second' | Select-Object -Last 1
    Add-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} {1} exit {2} {3}" -f (Get-Date), $name, $LASTEXITCODE, $(if ($line) { $line.Line.Trim() } else { '' }))
}

foreach ($round in 1, 2) {
    $order = @($variants.Keys)
    if ($round -eq 2) { [array]::Reverse($order) }      # the other order: warming up and throttling do not favour one side
    foreach ($w in $windows.Keys) {
        foreach ($v in $order) { Bench "${w}_${v}_r$round" "$($windows[$w]) $($variants[$v])" }
    }
}
# Each speed change on its own, first window.
Bench 'a_nomotion_r1'   "$($windows['a']) --app tree\cand --set frontend_motion=false"
Bench 'a_nolook_r1'     "$($windows['a']) --app tree\cand --set segmentation.refinement.lookahead_frames=0"
Bench 'a_nomotion_r2'   "$($windows['a']) --app tree\cand --set frontend_motion=false"
Bench 'a_nolook_r2'     "$($windows['a']) --app tree\cand --set segmentation.refinement.lookahead_frames=0"
cmd /c "E:\Python\python.exe -X utf8 fps_report.py $Out > $Out\report.txt 2>&1"
Add-Content -Encoding utf8 "$Out\progress.log" 'DONE'
