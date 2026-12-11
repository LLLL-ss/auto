# Recomputes the drawn corridor from the cached baseline frames with a few vehicle_anchor settings
# (analysis only, nothing in the project is changed). Results: anchor\<name>.pkl, anchor\<name>_acc.txt.
param([string]$Out = "anchor", [int]$Limit = 6000, [string[]]$Only = @())
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out 'progress.log'
Set-Content $log ((Get-Date -Format 'HH:mm:ss') + ' start')
$variants = [ordered]@{
    'a0'     = ''
    'tau15'  = '--set tau_s=0.15'
    'tau0'   = '--set tau_s=0.0'
    'blend5' = '--set blend_m=5.0'
    'full16' = '--set motion_full_until_m=16.0'
    'zero40' = '--set motion_zero_at_m=40.0'
    'med15'  = '--set motion_median_window_s=0.15'
}
foreach ($name in $variants.Keys) {
    if ($Only.Count -and ($Only -notcontains $name)) { continue }
    $rest = $variants[$name]
    cmd /c "E:\Python\python.exe -X utf8 steer_replay.py --cache cache_base --app tree\base --anchor --limit $Limit --out $Out\$name.pkl $rest > $Out\$name.log 2>&1"
    $code = $LASTEXITCODE
    cmd /c "E:\Python\python.exe -X utf8 corridor_acc.py $Out\$name.pkl > $Out\${name}_acc.txt 2>&1"
    Add-Content $log ((Get-Date -Format 'HH:mm:ss') + " $name exit $code")
}
Add-Content $log 'DONE'
