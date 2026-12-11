# Everything that is recorded for the final tree, one after the other (several steps depend on the wall clock
# or on the graphics card being free, so nothing else may run next to them).
$ErrorActionPreference = "Continue"
$out = "d:\codex_paper\output\code-audit-20261203-r5"
$rec = "d:\codex_paper\自动驾驶项目\07_整理记录\车辆输出安全补强_v0.32.4_20261203"
$app = "d:\codex_paper\自动驾驶项目\01_软件\rural_av_sim"
$py = "E:\Python\python.exe"
$env:YOLO_CONFIG_DIR = "$out\ultralytics"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:QT_QPA_PLATFORM = "offscreen"
Set-Location $app

function Run($name, $arguments, $stdout) {
    $started = Get-Date
    $p = Start-Process -FilePath $py -ArgumentList $arguments -NoNewWindow -PassThru -Wait `
        -RedirectStandardOutput $stdout -RedirectStandardError "$out\chain_$name.stderr.txt"
    "{0}  exit {1}  {2:n0} s" -f $name, $p.ExitCode, ((Get-Date) - $started).TotalSeconds
}

Run "bench_render" "`"$out\bench_render.py`" `"$out\bench_render.json`"" "$out\bench_render.txt"
Run "parked" "`"$rec\脚本\repro_no_steering_drives_vehicle.py`" 云E29729_1 17400 112" "$rec\复现输出\repro_no_steering_parked_after.txt"
Run "bypass" "`"$rec\脚本\repro_no_steering_drives_vehicle.py`" 云E29729_1 1160 96" "$rec\复现输出\repro_no_steering_bypass_after.txt"
Run "link_returns" "`"$rec\脚本\repro_link_returns_vehicle_still_driving.py`"" "$rec\复现输出\repro_link_returns_vehicle_still_driving_after.txt"
Run "manual_range" "`"$rec\脚本\repro_manual_out_of_range.py`"" "$rec\复现输出\repro_manual_out_of_range_after.txt"
Run "udp_estop" "`"$rec\脚本\repro_udp_estop_after_rejection.py`"" "$rec\复现输出\repro_udp_estop_after_rejection_after.txt"
Run "low_throttle_after" "`"$rec\脚本\repro_manual_low_throttle.py`"" "$rec\复现输出\repro_manual_low_throttle_after.txt"
$env:RURALAV_TREE = "$out\tree_as_found\01_软件\rural_av_sim"
Run "low_throttle_before" "`"$rec\脚本\repro_manual_low_throttle.py`"" "$rec\复现输出\repro_manual_low_throttle_before.txt"
Remove-Item Env:RURALAV_TREE
Run "full_tests" "-m pytest -q --durations=15 -p no:cacheprovider" "$rec\测试日志\全量测试_修改后_v0.32.4.log"
"chain done"
