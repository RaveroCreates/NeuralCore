param([Parameter(Mandatory)][string]$Workspace)
$ErrorActionPreference = 'Stop'
$runRoot = (Resolve-Path -LiteralPath $Workspace).Path
$runner = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'run_paper.py')).Path
$python = (Resolve-Path -LiteralPath (Join-Path $runRoot 'runtime/Scripts/pythonw.exe')).Path
if (!(Test-Path -LiteralPath (Join-Path $runRoot 'frozen/freeze.json'))) { throw 'Freeze required' }
$taskName = 'NeuralCore V11 NSE paper test'
$action = New-ScheduledTaskAction -Execute $python -Argument ('"{0}" "{1}"' -f $runner, $runRoot) -WorkingDirectory $PSScriptRoot
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing -and ($existing.Actions.Execute -ne $python -or $existing.Actions.Arguments -ne $action.Arguments)) {
    throw 'Another paper workspace owns this task name'
}
$trigger = New-ScheduledTaskTrigger -Once -At ((Get-Date).Date.AddMinutes(5)) -RepetitionInterval (New-TimeSpan -Minutes 30)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 25)
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTaskInfo -TaskName $taskName
