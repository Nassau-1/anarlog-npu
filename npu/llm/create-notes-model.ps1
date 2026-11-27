<#
.SYNOPSIS
  Creates the qwen3.5-4b-notes Ollama model used by anarlog (summaries, titles, chat).

.DESCRIPTION
  Pulls qwen3.5:4b, resolves the path of its GGUF blob, fills it into
  Modelfile.qwen3.5-4b-notes.in and runs `ollama create`. Building from the blob, not the
  tag, keeps the Go template in charge, so thinking stays off and the model keeps the
  completion and tools capabilities that anarlog requires.
#>
$ErrorActionPreference = "Stop"
$ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $ollama) { $ollama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe" }

& $ollama pull qwen3.5:4b
if ($LASTEXITCODE -ne 0) { throw "ollama pull failed" }

$from = (& $ollama show qwen3.5:4b --modelfile) | Where-Object { $_ -match '^FROM\s+(.+)$' } | Select-Object -First 1
$blob = ($from -replace '^FROM\s+', '').Trim()
if (-not (Test-Path $blob)) { throw "Could not resolve the qwen3.5:4b GGUF blob (got '$blob')" }

$template = Join-Path $PSScriptRoot "Modelfile.qwen3.5-4b-notes.in"
$modelfile = Join-Path ([IO.Path]::GetTempPath()) "Modelfile.qwen3.5-4b-notes"
(Get-Content $template -Raw).Replace("{{QWEN35_4B_BLOB}}", $blob) | Set-Content $modelfile -Encoding utf8
& $ollama create qwen3.5-4b-notes -f $modelfile
if ($LASTEXITCODE -ne 0) { throw "ollama create failed" }
Remove-Item $modelfile
& $ollama show qwen3.5-4b-notes | Select-String -Pattern "completion|tools|context"
