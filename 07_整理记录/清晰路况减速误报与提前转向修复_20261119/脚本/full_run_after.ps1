# 用软件自己的导出功能（main.py process，只写 CSV、不写标注视频）把四段录像用当前项目代码实际跑一遍，
# 再与 final\ 里的回放预测逐帧比较（full_run_check.py）。输出在 -Out 指定的文件夹，进度见其中的 progress.log，
# 最后一行为 DONE；比较结果在 check.txt。
#   powershell -NoProfile -ExecutionPolicy Bypass -File full_run_after.ps1                 全片（四段共约 2–3 小时，需要显卡）
#   powershell -NoProfile -ExecutionPolicy Bypass -File full_run_after.ps1 -End 125 -Out full_test   每段只跑前 125 秒
param([double]$End = 0, [string]$Out = 'full_after', [string[]]$Videos = @('29415_1', '29415_2', '29729_1', '29729_2'))
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$here = $PSScriptRoot
$app = 'D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim'
$source = 'D:\codex_paper\自动驾驶项目\02_原始数据\行车录像'
$target = Join-Path $here $Out
New-Item -ItemType Directory -Force $target | Out-Null
$log = Join-Path $target 'progress.log'
Set-Content -Encoding utf8 $log ("{0:HH:mm:ss} start" -f (Get-Date))
$range = ''
if ($End -gt 0) { $range = "--start 0 --end $End" }
Set-Location $app
foreach ($v in $Videos) {
    $video = Join-Path $source ("云E$v.mp4")
    cmd /c "E:\Python\python.exe -X utf8 main.py process `"$video`" $range --video off --out `"$target`" > `"$target\run_$v.log`" 2>&1"
    Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} {1} exit {2}" -f (Get-Date), $v, $LASTEXITCODE)
}
Set-Location $here
cmd /c "E:\Python\python.exe -X utf8 full_run_check.py --real `"$target`" --replay final > `"$target\check.txt`" 2>&1"
Add-Content -Encoding utf8 $log ("{0:HH:mm:ss} check exit {1}" -f (Get-Date), $LASTEXITCODE)
Add-Content -Encoding utf8 $log 'DONE'
