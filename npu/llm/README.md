# Anarlog Local LLM Setup (Windows / Intel Core Ultra)

Local LLM serving via Ollama on Intel Graphics (Vulkan iGPU), keeping the Intel NPU free for speech recognition.

## Install & Configure

1. Install Ollama for the current user (no admin required):

   ```powershell
   winget install --id Ollama.Ollama -e --accept-package-agreements --accept-source-agreements
   ```

2. Enable Intel integrated GPU acceleration (Vulkan) for the current user:

   ```powershell
   [Environment]::SetEnvironmentVariable("OLLAMA_VULKAN", "1", "User")
   [Environment]::SetEnvironmentVariable("OLLAMA_IGPU_ENABLE", "1", "User")
   ```

   Without `OLLAMA_IGPU_ENABLE=1`, Ollama 0.40.18 falls back to `100% CPU` on Core Ultra iGPUs even when `OLLAMA_VULKAN` is `true`.

3. Pull the base model and create the `qwen3-8b-notes` variant from [Modelfile.qwen3-8b-notes](Modelfile.qwen3-8b-notes) in this folder. It sets a 32k context and turns thinking off for `/v1/chat/completions`, while keeping the `completion` and `tools` capabilities:

   ```powershell
   ollama pull qwen3:8b
   ollama create qwen3-8b-notes -f npu\llm\Modelfile.qwen3-8b-notes
   ```

   Why a custom Modelfile instead of stock `qwen3:8b`:
   - Stock `qwen3:8b` defaults to `num_ctx 4096`, which truncates 1-hour meeting transcripts (~13k+ tokens).
   - Stock `qwen3:8b` enables thinking by default on `/v1/chat/completions`, emitting reasoning into `message.reasoning` / `delta.reasoning`. That exhausts Anarlog's 128-token `title` budget before any title text is emitted and adds unnecessary latency to summaries.

## Modelfile

The template keeps Ollama's Go-template tool-calling path: removing the `.Thinking` markers makes Ollama fall back to a chatml template that returns HTTP 500 on `tools`. It appends ` /no_think` to the last user turn and pre-fills an empty `<think>` block, because anarlog's Reasoning effort setting has no "none" option.

## Anarlog Settings

Under **Settings -> Intelligence**:

- **Provider**: `Ollama`
- **Base URL**: `http://127.0.0.1:11434/v1` (default)
- **Model**: `qwen3-8b-notes:latest`
- **Reasoning effort**: `Default`

## Measured Performance (Core Ultra 7 355, 32 GB RAM, Ollama 0.40.18)

| Config | Workload | Prompt eval | Generation | TTFT | Total time |
| --- | --- | --- | --- | --- | --- |
| CPU (`100% CPU`, 4k ctx) | ~1.7k tok prompt | 22.6 tok/s | 5.1 tok/s | 75.5 s | 88.4 s |
| iGPU Vulkan (`100% GPU`, 4k ctx) | ~1.7k tok prompt | 400.8 tok/s | 11.6 tok/s | 4.3 s | 9.4 s (warm) |
| `qwen3-8b-notes` (iGPU, 32k ctx) | 3,126 tok EN summary | 329.7 tok/s | 12.7 tok/s | 9.5 s | 37.5 s |
| `qwen3-8b-notes` (iGPU, 32k ctx) | 6,746 tok FR summary | 318.0 tok/s | 10.6 tok/s | 21.2 s | 123.8 s |
| `qwen3-8b-notes` (iGPU, 32k ctx) | 14,742 tok (~1 h) FR summary | 259.4 tok/s | 8.0 tok/s | 56.8 s | 149.9 s |

- `ollama ps` reports `10.0 GB` (`100% GPU`, `CONTEXT 32768`); `llama-server` uses ~5.6â€“14.6 GB private RAM depending on prompt-cache retention and does not touch the NPU.
- Ensure `ollama serve` starts at login (via the Ollama tray app or a user-level logon task) and binds to `127.0.0.1:11434` only.
