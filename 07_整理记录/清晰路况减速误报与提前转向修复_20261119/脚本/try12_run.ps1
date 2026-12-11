# Trial of edit 12 on a scratch copy of the candidate tree (tree\try12); tree\cand is not touched.
# Replays base / cand / try12 on the same first <Limit> chunks of every video and compares them.
param([string]$Out = 'try12', [int]$Limit = 20)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$log = "$Out\progress.log"
Set-Content $log ((Get-Date -Format 'HH:mm:ss') + ' start')
function Py([string]$file, [string]$rest) {
    cmd /c "E:\Python\python.exe -X utf8 $rest > $Out\$file 2>&1"
    Add-Content $log ((Get-Date -Format 'HH:mm:ss') + " $file exit $LASTEXITCODE")
}
if (Test-Path tree\try12) { Remove-Item -Recurse -Force tree\try12 }
foreach ($part in 'ruralav', 'configs') {
    robocopy "tree\cand\$part" "tree\try12\$part" /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
}
Py 'apply.txt'      'edit.py edits\12_stale_return_hidden.json --root tree\try12'
Py 'run_base.txt'   "steer_replay.py --cache cache_base --app tree\base --limit $Limit --out $Out\steer_base.pkl"
Py 'run_cand.txt'   "steer_replay.py --cache cache_base --app tree\cand --limit $Limit --out $Out\steer_cand.pkl"
Py 'run_try12.txt'  "steer_replay.py --cache cache_base --app tree\try12 --limit $Limit --out $Out\steer_try12.pkl"
Py 'steer_eval.txt' "steer_eval.py $Out\steer_base.pkl $Out\steer_cand.pkl $Out\steer_try12.pkl"
Py 'opposite.txt'   "opposite.py $Out\steer_base.pkl $Out\steer_cand.pkl $Out\steer_try12.pkl --list 6"
Py 'cmp.txt'        "steer_cmp.py $Out\steer_cand.pkl $Out\steer_try12.pkl"
Py 'banner.txt'     "banner_by_turn.py $Out\steer_cand.pkl $Out\steer_try12.pkl"
Add-Content $log 'DONE'
