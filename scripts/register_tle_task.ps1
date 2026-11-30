param(
    [string]$InstallRoot = (Join-Path $env:LOCALAPPDATA 'OrbitStudio'),
    [string]$PythonExe
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $InstallRoot).Path
$launcher = (Get-Item -LiteralPath (Join-Path $root 'start.py')).FullName
if (-not $PythonExe) {
    $PythonExe = (& py -3.13 -I -c "import sys; from pathlib import Path; print(Path(sys.executable).with_name('pythonw.exe'))").Trim()
}
$python = (Get-Item -LiteralPath $PythonExe).FullName
$taskName = 'Orbit Studio Daily TLE Sync'
$description = 'Orbit Studio daily TLE history sync'
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing -and $existing.Description -ne $description) {
    throw "A different scheduled task already uses the name '$taskName'."
}
$action = New-ScheduledTaskAction -Execute $python -Argument ('-I -B "' + $launcher + '" --sync-tle') -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Daily -At ([DateTimeOffset]::UtcNow.UtcDateTime.Date.ToLocalTime())
$trigger.StartBoundary = [datetime]::UtcNow.Date.ToString('yyyy-MM-ddT00:00:00Z')
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Hours 1) -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Description $description -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
Get-ScheduledTaskInfo -TaskName $taskName | Select-Object TaskName, NextRunTime, LastTaskResult
