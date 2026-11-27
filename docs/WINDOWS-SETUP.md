# Anarlog 2.x on Windows (Local NPU + Ollama Setup)

This guide covers installing, verifying, and configuring the native GPUI desktop app (`2.x`) on Windows 11 with a fully local transcription shim (Intel NPU) and local LLM (Ollama).

## 1. Install and Verify (2.x)

### Download and verify signatures

Query the stable Windows NSIS update feed (replace `<version>` with your current or baseline version, e.g. `1.4.36`):

```powershell
$feed = Invoke-RestMethod -Uri "https://desktop.anarlog.so/update/windows-x86_64-nsis/<version>?channel=stable"
$outDir = ".\anarlog-$($feed.version)"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$installer = Join-Path $outDir "Anarlog_$($feed.version)_x64-setup.exe"
$sigPath = "$installer.sig"

Invoke-WebRequest -Uri $feed.url -OutFile $installer
[System.IO.File]::WriteAllText($sigPath, $feed.signature, [System.Text.UTF8Encoding]::new($false))
```

Verify both signatures before installing:

1. **Authenticode signature** (must be `Valid` and signed by `Fastrepl, Inc.`):

   ```powershell
   Get-AuthenticodeSignature $installer | Format-List Status, StatusMessage, SignerCertificate
   ```

2. **Updater minisign signature** (run from the repo root; `.sig` must contain the raw base64 `signature` string from the feed):

   ```powershell
   $env:CARGO_TARGET_DIR = "$env:TEMP\anarlog-verifier-target"
   cargo run --locked -p updater-core --bin verify-updater-signature -- `
     $installer $sigPath apps\desktop\src-tauri\tauri.conf.json
   ```

   (`apps\desktop\src-tauri\tauri.conf.stable.json` inherits `plugins.updater.pubkey` from `apps\desktop\src-tauri\tauri.conf.json`.)

### Back up and install

Close any running `anarlog` process, back up `%APPDATA%\anarlog`, and run the per-user NSIS installer silently:

```powershell
Get-Process -Name anarlog -ErrorAction SilentlyContinue | Stop-Process -Force
Copy-Item "$env:APPDATA\anarlog" "$env:APPDATA\anarlog-backup-$(Get-Date -Format 'yyyyMMdd-HHmmss')" -Recurse

$proc = Start-Process -FilePath $installer -ArgumentList @("/S") -PassThru
$proc.WaitForExit()
$proc.ExitCode
```

Per-user NSIS installs to `%LOCALAPPDATA%\Anarlog` and replaces an existing `1.x` entry under `HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Anarlog`.

Verify the installed binary metadata:

```powershell
& "$env:LOCALAPPDATA\Anarlog\anarlog.exe" --print-package
```

Expected output reports `"channel":"stable"`, `"bundle_type":"Nsis"`, and the installed `"version"`.

## 2. Data, Settings, Credentials, and Logs

| Item | Location | Notes |
| --- | --- | --- |
| Database & settings | `%APPDATA%\anarlog\app.db` | SQLite DB (`app_settings` table); opened in place by 2.x |
| Legacy UI/updater store | `%APPDATA%\anarlog\store.json` | Kept in sync for rollback (`updater2`, `analytics`, `desktop`, `tray`) |
| GPUI takeover marker | `%APPDATA%\anarlog\gpui-takeover.json` | Written once on first 2.x channel launch |
| Session storage | `%LOCALAPPDATA%\com.hyprnote.stable\` | `auth.json` / DPAPI auth state |
| API keys | Windows Credential Manager | Service `com.anarlog.stable.secure-store`, target `ai-provider-api-keys:<kind>:<provider>.com.anarlog.stable.secure-store` |
| App logs (2.x) | stdout / stderr (`RUST_LOG`) | GPUI logs via `tracing_subscriber` (default `warn`), with no built-in file logger |

To inspect 2.x logs on Windows, launch from PowerShell with `RUST_LOG` set and streams redirected:

```powershell
$env:RUST_LOG = "info,sqlx=warn"
Start-Process -FilePath "$env:LOCALAPPDATA\Anarlog\anarlog.exe" `
  -RedirectStandardOutput ".\anarlog-stdout.log" `
  -RedirectStandardError ".\anarlog-stderr.log"
```

## 3. Local Configuration and Privacy Toggles

Always close Anarlog before editing `%APPDATA%\anarlog\app.db` directly.

### Transcription (`custom` -> NPU shim)

In `app_settings` (JSON-encoded `value_json`):

- `current_stt_provider`: `"custom"`
- `current_stt_model`: `"nemotron-npu"`
- `ai_provider:stt:custom`: `{"type":"stt","base_url":"http://127.0.0.1:8765/v1","api_key":""}`

In Windows Credential Manager:

- Target `ai-provider-api-keys:stt:custom.com.anarlog.stable.secure-store` must exist with a **non-empty** value (for example `"local"`). GPUI 2.x requires a non-empty API key for all STT providers, including `custom`.

### Intelligence (`ollama` -> local model)

In `app_settings`:

- `current_llm_provider`: `"ollama"`
- `current_llm_model`: `"qwen3-8b-notes:latest"`
- `ai_provider:llm:ollama`: `{"type":"llm","base_url":"http://127.0.0.1:11434/v1","api_key":""}`

Ollama does not require an API key in Credential Manager.

### Privacy and update toggles

In `app_settings`, explicitly set all four booleans to `false` (schema defaults are `true` when absent):

- `telemetry_consent`: `false` (gates PostHog analytics)
- `crash_reporting_consent`: `false` (gates Sentry event/breadcrumb delivery)
- `cloud_sync_enabled`: `false` (disables CloudSync)
- `automatic_updates`: `false` (disables automatic background download and install; note that 2.x still performs startup and periodic version checks against the update feed)

For rollback parity with `1.x`, `%APPDATA%\anarlog\store.json` also keeps:

- `analytics`: `{"Disabled":true}`
- `updater2`: `{"AutomaticUpdatesEnabled":false,...}`

## 4. Local Services Autostart

### NPU STT Shim (`AnarlogNpuShim`)

- **Registered via**: `npu\shim\tools\install_autostart.ps1` (per-user `AtLogOn` Scheduled Task).
- **Runs**: `npu\shim\.venv\Scripts\pythonw.exe` executing `%LOCALAPPDATA%\anarlog-npu-shim\run_shim.py --port 8765 --max-bytes 5242880 --backups 3` with `ANARLOG_NPU_ENGINE=npu`.
- **Logs**: `%LOCALAPPDATA%\anarlog-npu-shim\logs\shim.log` (size-rotated).
- **Health check**: `Invoke-RestMethod http://127.0.0.1:8765/health` (expects `{"status":"ok"}`).

### Ollama (`OllamaServeUser`)

- **Registered via**: per-user `AtLogOn` Scheduled Task running `wscript.exe "%LOCALAPPDATA%\Ollama\start-ollama-serve.vbs"`, which launches `%LOCALAPPDATA%\Programs\Ollama\ollama.exe serve` hidden on `127.0.0.1:11434`.
- **Environment**: user variables `OLLAMA_VULKAN=1` and `OLLAMA_IGPU_ENABLE=1` (routes inference to Intel iGPU Vulkan so the NPU stays dedicated to STT; see `npu\llm\README.md`).
- **Model**: `qwen3-8b-notes:latest`, created from `npu\llm\Modelfile.qwen3-8b-notes`.
- **Health / model check**: `Invoke-RestMethod http://127.0.0.1:11434/api/tags` (verify `qwen3-8b-notes:latest` is listed).
