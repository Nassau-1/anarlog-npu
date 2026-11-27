<#
.SYNOPSIS
  Contract check between the NPU shim and anarlog's real STT client code in this checkout.

.DESCRIPTION
  Run it after every sync with upstream (git fetch upstream; git merge upstream/main).
  1. Runs the shim's pytest suite.
  2. Starts the shim with the fake engine on a spare port (it never touches the NPU or
     the autostarted shim on 8765).
  3. Builds and runs npu/compat/rust-client-harness, which drives the shim through the
     upstream owhisper-client / listener stop path that both the 1.x (Tauri) and 2.x
     (GPUI) desktop apps use.
  Exits non-zero if anything fails. If it fails after an upstream merge, the client
  protocol changed: fix the shim before relying on the new app version.

.PARAMETER Engine
  fake (default, protocol only) or npu (real model; needs ANARLOG_NPU_FIXTURES).
#>
param(
    [ValidateSet("fake", "npu")] [string] $Engine = "fake",
    [int] $Port = 18765
)

$ErrorActionPreference = "Stop"
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$shim = Join-Path $repo "npu\shim"
$harness = Join-Path $PSScriptRoot "rust-client-harness"
$python = Join-Path $shim ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Shim venv missing: create npu\shim\.venv first (see npu\shim\README.md)." }
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path $cargoBin) -and ($env:Path -notlike "*$cargoBin*")) { $env:Path += ";$cargoBin" }

Write-Host "== 1/3 shim tests" -ForegroundColor Cyan
Push-Location $shim
try {
    & $python -m pytest tests -q -p no:cacheprovider
    if ($LASTEXITCODE -ne 0) { throw "shim tests failed" }
} finally { Pop-Location }

Write-Host "== 2/3 build upstream client harness" -ForegroundColor Cyan
Push-Location $harness
try {
    cargo build --quiet
    if ($LASTEXITCODE -ne 0) { throw "harness build failed (upstream client crates changed?)" }
} finally { Pop-Location }
$exe = Join-Path $harness "target\debug\rust-client-harness.exe"

Write-Host "== 3/3 run harness against shim (engine=$Engine, port=$Port)" -ForegroundColor Cyan
$env:ANARLOG_NPU_ENGINE = $Engine
$log = Join-Path ([IO.Path]::GetTempPath()) "anarlog-npu-compat-shim.log"
$proc = Start-Process -FilePath $python -ArgumentList "-m", "anarlog_npu_shim", "--port", "$Port" `
    -WorkingDirectory $shim -PassThru -WindowStyle Hidden -RedirectStandardError $log
try {
    $ready = $false
    foreach ($i in 1..120) {
        try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 | Out-Null; $ready = $true; break }
        catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) { throw "shim did not become healthy; see $log" }
    & $exe --mode $Engine --base-url "http://127.0.0.1:$Port/v1"
    if ($LASTEXITCODE -ne 0) { throw "upstream client contract check FAILED" }
} finally {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
}
Write-Host "Contract check passed." -ForegroundColor Green
