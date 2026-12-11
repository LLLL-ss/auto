# Exports short stretches of 29415_1 with the software's own export, each starting cold at a different frame,
# and prints what the software shows at frame 2907 (the frame of the reported screenshot).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File seek_export.ps1 -Out seek_e2e_before [-App tree\base]
#
# Without -App the project code as it is on disk is used. One line per start frame in <Out>\progress.log, last line DONE.
param([string]$Out = 'seek_e2e_before', [string]$App = '')
$ErrorActionPreference = 'Continue'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$log = Join-Path $Out 'progress.log'
# start second = start frame / 15.995431779267037 (the frame rate of the file); export.py rounds start * fps
$starts = @(@(2893, '180.8641'), @(2894, '180.9267'), @(2900, '181.3018'), @(2901, '181.3643'), @(2902, '181.4268'))
Add-Content $log ('{0} BEGIN app {1}' -f (Get-Date -Format 'HH:mm:ss'), $(if ($App) { $App } else { 'project' }))
foreach ($s in $starts) {
    $frame = $s[0]
    $dir = Join-Path $Out ('start_{0}' -f $frame)
    $a = @('-X', 'utf8', 'e2e_export.py', '--out', $dir, '--start', $s[1], '--end', '182.4', '--frames', '2907', '2915')
    if ($App) { $a += @('--app', $App) }
    & E:\Python\python.exe @a 2>$null | Out-File -Encoding utf8 (Join-Path $Out ('start_{0}.txt' -f $frame))
    Add-Content $log ('{0} start {1} exit {2}' -f (Get-Date -Format 'HH:mm:ss'), $frame, $LASTEXITCODE)
}
Add-Content $log 'DONE'
