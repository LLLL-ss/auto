# 复现本项目的全部结果：OSD 文字 → 相机自标定（焦距/FOE）→ 4 段整段视频（CSV）→ 4 段 60 秒标注演示片段 → 汇总表（含 GPS 弱参考检验）。
# 本文件须保存为带 BOM 的 UTF-8（Windows PowerShell 5.1 才能正确读取中文路径）。
# 用法（在项目根目录）：powershell -ExecutionPolicy Bypass -File tools\run_all.ps1 -VideoDir "C:\path\to\videos"
param([string]$VideoDir = "C:\Users\l\Desktop\save\实验")
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$names = "云E29415_1.mp4", "云E29415_2.mp4", "云E29729_1.mp4", "云E29729_2.mp4"
$videos = $names | ForEach-Object { Join-Path $VideoDir $_ }
if (-not (Test-Path "outputs\osd\云E29729_2_osd.csv")) { python tools\extract_osd.py @videos --hz 2 }
if (-not (Test-Path "calib\selfcal\云E29729.json")) { python tools\self_calibrate.py @videos; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
python main.py process @videos --video off; if ($LASTEXITCODE) { exit $LASTEXITCODE }
$demo = @(@("云E29415_1.mp4", 330, 390), @("云E29415_2.mp4", 290, 350), @("云E29729_1.mp4", 300, 360), @("云E29729_2.mp4", 940, 1000))
foreach ($d in $demo) { python main.py process (Join-Path $VideoDir $d[0]) --start $d[1] --end $d[2] --video on --out outputs\demo; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
python tools\summarize_runs.py
