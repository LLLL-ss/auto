# Each of the two speed changes on its own, measured again (the first measurement ran them on one window only,
# and its two rounds disagreed by 31 %). Run only while nothing else uses the GPU or the CPU.
#   powershell -NoProfile -ExecutionPolicy Bypass -File fps_ablation.ps1 [-Out fps2] [-Frames 320]
# cand     : changed source, default settings (both speed changes on)
# nomotion : frontend_motion=false                               (only the early B2 inference is on)
# nolook   : segmentation.refinement.lookahead_frames=0          (only the optical flow in the front-end process is on)
# off      : both off
# The second round runs the variants in the opposite order. Before every run the load of the machine is noted.
param([string]$Out = 'fps2', [int]$Frames = 320)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
Set-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} start" -f (Get-Date))

$windows = [ordered]@{
    'a' = '--video 29415_1 --start 2800'
    'b' = '--video 29729_1 --start 5200'
    'd' = '--video 29415_2 --start 2000'
}
$variants = [ordered]@{
    'cand'     = '--app tree\cand'
    'nomotion' = '--app tree\cand --set frontend_motion=false'
    'nolook'   = '--app tree\cand --set segmentation.refinement.lookahead_frames=0'
    'off'      = '--app tree\cand --set frontend_motion=false --set segmentation.refinement.lookahead_frames=0'
}
function Load {
    $gpu = try { ((& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) -join ' ').Trim() } catch { 'n/a' }
    $cpu = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
    "cpu $cpu %, gpu $gpu"
}
function Bench([string]$name, [string]$rest) {
    $before = Load
    cmd /c "E:\Python\python.exe -X utf8 gui_bench.py $rest --frames $Frames --out $Out\$name.json > $Out\$name.log 2>&1"
    $code = $LASTEXITCODE
    $line = Select-String -Path "$Out\$name.log" -Pattern 'frames per second' | Select-Object -Last 1
    Add-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} {1} exit {2} {3} | before: {4}" -f (Get-Date), $name, $code, $(if ($line) { $line.Line.Trim() } else { '' }), $before)
}

foreach ($round in 1, 2) {
    $order = @($variants.Keys)
    if ($round -eq 2) { [array]::Reverse($order) }
    foreach ($w in $windows.Keys) {
        foreach ($v in $order) { Bench "${w}_${v}_r$round" "$($windows[$w]) $($variants[$v])" }
    }
}
cmd /c "E:\Python\python.exe -X utf8 fps_report.py $Out > $Out\report.txt 2>&1"
Add-Content -Encoding utf8 "$Out\progress.log" 'DONE'
