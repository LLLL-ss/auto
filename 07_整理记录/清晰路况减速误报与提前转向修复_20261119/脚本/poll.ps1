# Waits up to -Seconds (stops early when the number of finished cache jobs reaches -Until, or when the file
# given by -Log ends with DONE) and prints one line per cache job.
param([int]$Seconds = 40, [int]$Until = 5, [string]$Log = '')
$here = $PSScriptRoot
function Finished { @(Get-ChildItem "$here\cache_base_*.log" | Where-Object { (Get-Content $_.FullName -Encoding UTF8 | Select-Object -Last 1) -eq 'DONE' }).Count }
function LogDone { $Log -and (Test-Path "$here\$Log") -and ((Get-Content "$here\$Log" -Encoding UTF8 | Select-Object -Last 1) -eq 'DONE') }
$t = 0
while ($t -lt $Seconds -and (Finished) -lt $Until -and -not (LogDone)) { Start-Sleep -Seconds 4; $t += 4 }
$parts = Get-ChildItem "$here\cache_base_*.log" | ForEach-Object { (Get-Content $_.FullName -Encoding UTF8 | Select-Object -Last 1) -replace ' fps', '' }
(Get-Date -Format 'HH:mm:ss') + ' | ' + ($parts -join ' | ')
if ($Log -and (Test-Path "$here\$Log")) { Get-Content "$here\$Log" -Encoding UTF8 | Select-Object -Last 3 }
