# Before/after comparison on the cached frames of the four recordings. Results in .\final (progress.log ends with DONE).
#   powershell -NoProfile -ExecutionPolicy Bypass -File final_eval.ps1 [-Out final]
# tree\base: the source before the changes (it made the cache); tree\cand: the changed source.
param([string]$Out = 'final')
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
Set-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} start" -f (Get-Date))

function Py([string]$file, [string]$rest) {
    # cmd redirects the bytes Python writes (UTF-8) without re-encoding them.
    cmd /c "E:\Python\python.exe -X utf8 $rest > $Out\$file 2>&1"
    Add-Content -Encoding utf8 "$Out\progress.log" ("{0:HH:mm:ss} {1} exit {2}" -f (Get-Date), $file, $LASTEXITCODE)
}

Py 'slim.txt'              'slim.py --cache cache_base'
Py 'fsm_base.txt'          "fsm_replay.py --cache cache_base_slim --app tree\base --save $Out\fsm_base.pkl --list 5"
Py 'fsm_cand.txt'          "fsm_replay.py --cache cache_base_slim --app tree\cand --save $Out\fsm_cand.pkl --list 5"
Py 'fsm_diff.txt'          "fsm_diff.py $Out\fsm_base.pkl $Out\fsm_cand.pkl --text"
Py 'advice_base.txt'       "advice_episodes.py --cache cache_base_slim --result $Out\fsm_base.pkl"
Py 'advice_cand.txt'       "advice_episodes.py --cache cache_base_slim --result $Out\fsm_cand.pkl"
Py 'flicker_base.txt'      "advice_flicker.py --result $Out\fsm_base.pkl"
Py 'flicker_cand.txt'      "advice_flicker.py --result $Out\fsm_cand.pkl --list"
Py 'hazard_tracks.txt'     "hazard_tracks.py --cache cache_base_slim --result $Out\fsm_cand.pkl"
Py 'signal_stats.txt'      'signal_stats.py --cache cache_base_slim'
Py 'signal_near.txt'       "signal_near.py --cache cache_base_slim --result $Out\fsm_cand.pkl"
Py 'steer_base_run.txt'    "steer_replay.py --cache cache_base --out $Out\steer_base.pkl --app tree\base"
Py 'steer_cand_run.txt'    "steer_replay.py --cache cache_base --out $Out\steer_cand.pkl --app tree\cand"
Py 'steer_eval.txt'        "steer_eval.py $Out\steer_base.pkl $Out\steer_cand.pkl"
Py 'steer_cmp.txt'         "steer_cmp.py $Out\steer_base.pkl $Out\steer_cand.pkl"
Py 'banner_by_turn.txt'    "banner_by_turn.py $Out\steer_base.pkl $Out\steer_cand.pkl"
Py 'corridor_acc_base.txt' "corridor_acc.py $Out\steer_base.pkl"
Py 'corridor_acc_cand.txt' "corridor_acc.py $Out\steer_cand.pkl"
Py 'opposite.txt'          "opposite.py $Out\steer_base.pkl $Out\steer_cand.pkl --list 12"
Py 'frame_2907.txt'        "frame_view.py --dir $Out --video 29415_1 --first 2860 --last 3000 --step 4"
Py 'seek_scan_base.txt'    'seek_scan.py --cache cache_base --app tree\base --video 29415_1 --frame 2907 --first 2850'
Py 'seek_scan_cand.txt'    'seek_scan.py --cache cache_base --app tree\cand --video 29415_1 --frame 2907 --first 2850'
Py 'seek_base.txt'         "seek_eval.py --cache cache_base --app tree\base --steer $Out\steer_base.pkl --list 6"
Py 'seek_cand.txt'         "seek_eval.py --cache cache_base --app tree\cand --steer $Out\steer_base.pkl --list 6"
Add-Content -Encoding utf8 "$Out\progress.log" 'DONE'
