[CmdletBinding()]
param(
    [string]$TaskName = "AnarlogNpuShim",
    [switch]$PurgeLogs
)

$ErrorActionPreference = "Stop"

$Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -ne $Existing) {
    if ($Existing.State -eq "Running") {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 1
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Unregistered scheduled task '$TaskName'."
} else {
    Write-Output "Scheduled task '$TaskName' was not registered."
}

$StateDir = Join-Path $env:LOCALAPPDATA "anarlog-npu-shim"
$LauncherPath = Join-Path $StateDir "run_shim.py"
if (Test-Path -LiteralPath $LauncherPath) {
    Remove-Item -LiteralPath $LauncherPath -Force
    Write-Output "Removed launcher '$LauncherPath'."
}

if ($PurgeLogs) {
    $LogDir = Join-Path $StateDir "logs"
    if (Test-Path -LiteralPath $LogDir) {
        Remove-Item -LiteralPath $LogDir -Recurse -Force
        Write-Output "Removed logs directory '$LogDir'."
    }
}
