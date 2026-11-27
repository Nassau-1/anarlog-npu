[CmdletBinding()]
param(
    [string]$TaskName = "AnarlogNpuShim",
    [int]$Port = 8765,
    [int]$MaxLogBytes = 5242880,
    [int]$LogBackups = 3,
    [switch]$NoStart
)

$ErrorActionPreference = "Stop"

$ShimDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonwExe = Join-Path $ShimDir ".venv\Scripts\pythonw.exe"
if (-not (Test-Path -LiteralPath $PythonwExe)) {
    throw "Virtualenv pythonw.exe not found at '$PythonwExe'. Create .venv and install the shim first (see npu/shim/README.md)."
}

$StateDir = Join-Path $env:LOCALAPPDATA "anarlog-npu-shim"
$LogDir = Join-Path $StateDir "logs"
$LauncherPath = Join-Path $StateDir "run_shim.py"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$LauncherCode = @'
"""Windowless launcher for anarlog_npu_shim with rotating file logs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading


class RotatingLogStream:
    """Thread-safe text stream that rotates when a log file exceeds max_bytes."""

    encoding = "utf-8"
    errors = "replace"

    def __init__(self, log_path: Path, max_bytes: int, backup_count: int) -> None:
        self._log_path = log_path
        self._max_bytes = max(1024, max_bytes)
        self._backup_count = max(1, backup_count)
        self._lock = threading.Lock()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._open_file()

    def _open_file(self):
        return open(self._log_path, "a", encoding=self.encoding, errors=self.errors, buffering=1)

    def _rotate_if_needed(self, incoming_len: int) -> None:
        try:
            current_size = self._log_path.stat().st_size if self._log_path.exists() else 0
        except OSError:
            current_size = 0
        if current_size + incoming_len <= self._max_bytes:
            return

        self._file.close()
        for idx in range(self._backup_count, 0, -1):
            src = self._log_path if idx == 1 else self._log_path.with_name(f"{self._log_path.name}.{idx - 1}")
            dst = self._log_path.with_name(f"{self._log_path.name}.{idx}")
            if dst.exists():
                dst.unlink()
            if src.exists():
                src.replace(dst)
        self._file = self._open_file()

    def write(self, text: str) -> int:
        if not text:
            return 0
        encoded_len = len(text.encode(self.encoding, errors=self.errors))
        with self._lock:
            self._rotate_if_needed(encoded_len)
            self._file.write(text)
            self._file.flush()
        return len(text)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        with self._lock:
            self._file.flush()

    def isatty(self) -> bool:
        return False

    def close(self) -> None:
        with self._lock:
            self._file.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run anarlog_npu_shim with rotating logs")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-bytes", type=int, default=5 * 1024 * 1024)
    parser.add_argument("--backups", type=int, default=3)
    args = parser.parse_args()

    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        raise RuntimeError("LOCALAPPDATA environment variable is not set")

    log_path = Path(local_app_data) / "anarlog-npu-shim" / "logs" / "shim.log"
    stream = RotatingLogStream(log_path, max_bytes=args.max_bytes, backup_count=args.backups)
    sys.stdout = stream
    sys.stderr = stream

    os.environ["ANARLOG_NPU_ENGINE"] = "npu"
    os.environ["PYTHONUNBUFFERED"] = "1"

    import uvicorn

    uvicorn.run(
        "anarlog_npu_shim.app:app",
        host="127.0.0.1",
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
'@

Set-Content -LiteralPath $LauncherPath -Value $LauncherCode -Encoding UTF8

$CurrentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$Arguments = ('"{0}" --port {1} --max-bytes {2} --backups {3}' -f $LauncherPath, $Port, $MaxLogBytes, $LogBackups)

$Action = New-ScheduledTaskAction `
    -Execute $PythonwExe `
    -Argument $Arguments `
    -WorkingDirectory $ShimDir

$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $CurrentUser

$Principal = New-ScheduledTaskPrincipal `
    -UserId $CurrentUser `
    -LogonType Interactive `
    -RunLevel Limited

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew

$Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -ne $Existing) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 1
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Principal $Principal `
    -Settings $Settings `
    -Description "Runs the local Anarlog NPU STT shim on 127.0.0.1:$Port with ANARLOG_NPU_ENGINE=npu." | Out-Null

Write-Output "Registered scheduled task '$TaskName' for user '$CurrentUser'."
Write-Output "  ShimDir:  $ShimDir"
Write-Output "  Launcher: $LauncherPath"
Write-Output "  LogsDir:  $LogDir"

if (-not $NoStart) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Output "Started scheduled task '$TaskName'."
}
