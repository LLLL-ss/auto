# Vehicle output before/after on the four recordings (CPU only, about 2 minutes).
#   powershell -NoProfile -ExecutionPolicy Bypass -File final_eval.ps1 [-Out ..\复现输出\final]
# tree\base\01_软件\rural_av_sim : the source before the change (extract v0.32.4_修改前.zip into tree\base)
# the project itself            : the changed source
# The per-frame cache (D:\codex_paper\output\clear-road-20261119\cache_base) and the advice replay
# (...\final\fsm_cand.pkl) were made on 2026-11-19; docs/clear_road_advice_v0280.md, "复现" step 1, says how.
param([string]$Out = '..\复现输出\final')
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$base = 'tree\base\01_软件\rural_av_sim'
Set-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} start" -f (Get-Date))

function Py([string]$file, [string]$rest) {
    # cmd redirects the bytes Python writes (UTF-8) without re-encoding them.
    cmd /c "E:\Python\python.exe -X utf8 $rest > $Out\$file 2>&1"
    Add-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} {1} exit {2}" -f (Get-Date), $file, $LASTEXITCODE)
}

Py 'replay_targets.txt'      "replay_targets.py --out $Out\targets.pkl --app $base"
Py 'sim_before.txt'          "simulate_output.py $Out\targets.pkl --out $Out\before.pkl --app $base"
Py 'sim_after.txt'           "simulate_output.py $Out\targets.pkl --out $Out\after.pkl"
Py 'sim_after_off.txt'       "simulate_output.py $Out\targets.pkl --out $Out\after_off.pkl --set steering.hysteresis_reversal_only=false steering.set_before_start=false"
Py 'sim_hysteresis_only.txt' "simulate_output.py $Out\targets.pkl --out $Out\hysteresis_only.pkl --set steering.set_before_start=false"
Py 'sim_start_only.txt'      "simulate_output.py $Out\targets.pkl --out $Out\start_only.pkl --set steering.hysteresis_reversal_only=false"
Py 'same_off.txt'            "compare_output.py --same $Out\before.pkl $Out\after_off.pkl"
Py 'compare.txt'             "compare_output.py $Out\targets.pkl before=$Out\before.pkl after=$Out\after.pkl hysteresis=$Out\hysteresis_only.pkl start=$Out\start_only.pkl"
Py 'exit_check.txt'          "exit_check.py $Out\targets.pkl $Out\before.pkl $Out\after.pkl"
Add-Content -Encoding utf8 "$Out\progress.log" 'DONE'
