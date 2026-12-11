# Before/after evaluation of the steering confidence on the cached frames of the four recordings.
#   powershell -NoProfile -ExecutionPolicy Bypass -File final_eval.ps1 [-Out final]
# tree\base\01_软件\rural_av_sim : the source before the change (extract v0.32.0_修改前.zip into tree\base)
# the project itself            : the changed source
# The cache (D:\codex_paper\output\clear-road-20261119\cache_base) and the advice replay of the current code
# (...\final\fsm_cand.pkl) were made on 2026-11-19; see 说明.md for how to regenerate them.
param([string]$Out = 'final')
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$fsm = 'D:\codex_paper\output\clear-road-20261119\final\fsm_cand.pkl'
$base = 'tree\base\01_软件\rural_av_sim'
Set-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} start" -f (Get-Date))

function Py([string]$file, [string]$rest) {
    # cmd redirects the bytes Python writes (UTF-8) without re-encoding them.
    cmd /c "E:\Python\python.exe -X utf8 $rest > $Out\$file 2>&1"
    Add-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} {1} exit {2}" -f (Get-Date), $file, $LASTEXITCODE)
}

Py 'replay_before.txt'       "diag_replay.py --out $Out\before.pkl --fsm $fsm --app $base"
Py 'replay_after.txt'        "diag_replay.py --out $Out\after.pkl --fsm $fsm"
Py 'replay_after_off.txt'    "diag_replay.py --out $Out\after_off.pkl --fsm $fsm --steer motion_support.enabled=false"
Py 'replay_after_noguard.txt' "diag_replay.py --out $Out\after_noguard.pkl --fsm $fsm --steer motion_support.guarded_max=0"
Py 'same_off.txt'            "same.py $Out\before.pkl $Out\after_off.pkl"
Py 'same_after.txt'          "same.py $Out\before.pkl $Out\after.pkl"
Py 'compare.txt'             "compare.py $Out\before.pkl $Out\after.pkl"
Py 'compare_noguard.txt'     "compare.py $Out\after_noguard.pkl"
Py 'banner_by_turn.txt'      "banner_by_turn.py $Out\before.pkl $Out\after.pkl"
Py 'remaining.txt'           "remaining.py $Out\before.pkl $Out\after.pkl --list 25"
Py 'off_after.txt'           "off_after.py $Out\after.pkl"
Py 'steer_eval.txt'          "steer_eval.py $Out\before.pkl $Out\after.pkl"
Py 'cause_before.txt'        "diag_low.py $Out\before.pkl --list 6"
Py 'explore_before.txt'      "explore.py $Out\before.pkl"
Py 'off_frames_before.txt'   "off_frames.py $Out\before.pkl --list 25"
Py 'trial_rules.txt'         "simulate2.py $Out\before.pkl"
Py 'trial_parameters.txt'    "simulate3.py $Out\before.pkl"
Py 'trial_wiper.txt'         "simulate5.py $Out\before.pkl"
Add-Content -Encoding utf8 "$Out\progress.log" 'DONE'
