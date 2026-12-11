# Tells the user that the unattended computations have finished, or stopped early (-Failed):
# window + three tones through notify_done.ps1. The texts are in notify_compute_msg.txt (UTF-8):
# line 1/2 = title/message when finished, line 3/4 = title/message when stopped early.
#   powershell -NoProfile -ExecutionPolicy Bypass -File notify_compute_done.ps1 [-Failed] [-Test]
# -Test: print the texts only, no window, no sound.
param([switch]$Failed, [switch]$Test)
$m = @(Get-Content "$PSScriptRoot\notify_compute_msg.txt" -Encoding UTF8)
$i = 0
if ($Failed) { $i = 2 }
if ($Test) { & "$PSScriptRoot\notify_done.ps1" -Title $m[$i] -Message $m[$i + 1] -Test }
else { & "$PSScriptRoot\notify_done.ps1" -Title $m[$i] -Message $m[$i + 1] }
