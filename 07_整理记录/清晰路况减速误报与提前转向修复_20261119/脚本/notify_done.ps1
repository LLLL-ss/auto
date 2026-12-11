# 完成提醒：弹出一个置顶窗口并响三声提示音。
# 本脚本由工作区助手（代号 W4K2XB）于 2026-11-19 编写，不是你电脑上原有的提醒脚本（按名字没有找到）。
# 只显示消息和发声，不读写其他文件，不联网。参数 -Test：只打印消息文字，不弹窗不发声。
param(
    [string]$Title = '自动驾驶项目：助手已输出完毕',
    [string]$Message = '本次任务已完成，结果和说明已写在对话里。',
    [switch]$Test
)
if ($Test) {
    Write-Output $Title
    Write-Output $Message
    exit 0
}
Add-Type -AssemblyName System.Windows.Forms
foreach ($tone in 880, 988, 1175) {
    try { [Console]::Beep($tone, 250) } catch { [System.Media.SystemSounds]::Exclamation.Play() }
}
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.ShowInTaskbar = $false
$owner.StartPosition = 'CenterScreen'
$owner.Size = New-Object System.Drawing.Size(1, 1)
$owner.Opacity = 0
$owner.Show()
[void][System.Windows.Forms.MessageBox]::Show($owner, $Message, $Title, 'OK', 'Information')
$owner.Close()
