# After the merge into the project, all with the project code as it is on disk and one job at a time:
#   1. the project's own test suite                                  -> pytest_project_after.txt
#   2. the software's export of 181.25-187.5 s of 29415_1            -> e2e_after\, e2e_after.txt
#   3. the five short exports of seek_export.ps1                     -> seek_e2e_after\
#   4. cold starts of the whole pipeline (real_seek_scan.py)         -> seek_real\project_after.txt
# Progress: after_merge.log, one line per step; the last line is DONE.
#   powershell -NoProfile -ExecutionPolicy Bypass -File after_merge.ps1 -App <the project's rural_av_sim folder>
param([Parameter(Mandatory = $true)][string]$App)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$here = $PSScriptRoot
Set-Location $here
$log = Join-Path $here 'after_merge.log'
function Note([string]$text) { Add-Content -Encoding utf8 $log ('{0} {1}' -f (Get-Date -Format 'HH:mm:ss'), $text) }
function Gpu { try { ((& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) -join ' ').Trim() } catch { 'n/a' } }

Note ('BEGIN gpu ' + (Gpu))
& (Join-Path $here 'pytest_full.ps1') -Root $App -Log 'pytest_project_after.txt'
Set-Location $here
$tail = @(Get-Content (Join-Path $here 'pytest_project_after.txt') -Tail 3)
Note ('PYTEST ' + $tail[0] + ' | ' + $tail[1])

cmd /c "E:\Python\python.exe -X utf8 e2e_export.py --out e2e_after --start 181.25 --end 187.5 > e2e_after.txt 2>&1"
Note "E2E_AFTER exit $LASTEXITCODE"

& (Join-Path $here 'seek_export.ps1') -Out 'seek_e2e_after'
Set-Location $here
Note 'SEEK_E2E_AFTER finished'

cmd /c "E:\Python\python.exe -X utf8 real_seek_scan.py --out seek_real\project_after.txt > seek_real\project_after.log 2>&1"
Note "REAL_SEEK_AFTER exit $LASTEXITCODE"
Note ('END gpu ' + (Gpu))
Note 'DONE'
