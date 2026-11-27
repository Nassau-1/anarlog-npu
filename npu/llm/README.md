# Anarlog local LLM setup (Windows / Intel Core Ultra)

Ollama serves the summary, title and chat model on the Intel iGPU (Vulkan), so the NPU stays free for speech recognition.

**Default model (decided 2026-11-27): `qwen3.5-4b-notes`**, Qwen3.5 4B at Q4 with a 32k context and thinking off. It replaced `qwen3-8b-notes` after a benchmark on this laptop with the usual apps open (Teams, Vivaldi, Excel). See the numbers below. `qwen3-8b-notes` stays installed as a rollback.

## Install and configure

1. Install Ollama for the current user (no admin needed):

   ```powershell
   winget install --id Ollama.Ollama -e --accept-package-agreements --accept-source-agreements
   ```

2. Start Ollama with explicit settings, not through its tray app. The tray app restarts `ollama serve` with the environment it captured at logon, which silently ignores settings added later. Start it from a logon task (hidden) that runs a `.cmd` file setting:

   ```bat
   set OLLAMA_HOST=127.0.0.1:11434
   set OLLAMA_VULKAN=1
   set OLLAMA_IGPU_ENABLE=1
   set OLLAMA_KEEP_ALIVE=30s
   set OLLAMA_MAX_LOADED_MODELS=1
   set OLLAMA_NUM_PARALLEL=1
   set OLLAMA_ORIGINS=http://tauri.localhost,https://tauri.localhost
   "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" serve
   ```

   - Without `OLLAMA_IGPU_ENABLE=1`, Ollama 0.40.18 falls back to 100% CPU on Core Ultra iGPUs, about 18x slower on long prompts.
   - `KEEP_ALIVE=30s` frees the model's ~6.5 GB right after the summary and title instead of holding it for 5 minutes. One loaded model with one request at a time keeps memory predictable during calls.
   - `OLLAMA_ORIGINS` is required: anarlog's Windows webview sends `Origin: http://tauri.localhost`, which Ollama rejects with 403 by default. The symptom is "No models available" in Settings -> Intelligence. Don't add `tauri://localhost`: it's already allowed by default, and listing it makes `ollama serve` panic.
   - Check with `ollama ps` after a request: `size_vram` should be about 4 GB, and the list should be empty 30 s later.

3. Create the model (this pulls `qwen3.5:4b`, about 3.4 GB):

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File npu\llm\create-notes-model.ps1
   ```

   The script builds from the GGUF blob of `qwen3.5:4b` using [Modelfile.qwen3.5-4b-notes.in](Modelfile.qwen3.5-4b-notes.in). With the plain tag, Ollama's built-in Qwen3.5 handling turns thinking on for `/v1/chat/completions`, and that uses up anarlog's 128-token title budget. The Go template keeps tool calling, which anarlog's model list requires (`completion` and `tools` capabilities), and pre-fills an empty `<think>` block, because anarlog's Reasoning effort setting has no "none" option.

## Anarlog settings

**Settings -> Intelligence**: provider `Ollama`, base URL `http://127.0.0.1:11434/v1` (default), model `qwen3.5-4b-notes:latest`, reasoning effort `Default`.

## Benchmark (2026-11-27, Core Ultra 7 355, 32 GB, Ollama 0.40.18, 32k context, anarlog's real prompts)

Before any model was loaded, about 13-15 GB of RAM was free with the user's apps open.

| Model | EN meeting (~3k tok) total | FR 1-hour meeting (~14k tok) total | Lowest free RAM | Verdict |
| --- | --- | --- | --- | --- |
| **`qwen3.5-4b-notes`** | **37 s** | **85 s** | **6.2 GiB** | Winner: titles within budget, bilingual chat and tool calls pass |
| `gemma4:e4b` (16k context) | 26 s | 74 s | 4.4 GiB | Runner-up: fastest, but changed a number in the French summary and dropped topics |
| `qwen3-8b-notes` (previous default) | 39 s | 153 s | 0.6 GiB | Too heavy beside Teams; kept for rollback |
| `qwen3.5:9b` (16k context) | ok | 153 s | 2.3 GiB | Good detail, too little headroom |
| `ministral-3:3b` (16k context) | ok | 182 s | 7.2 GiB | Repetitive, dropped topics |
| `ministral-3:8b`, `gemma4:12b`, `granite4.2:8b` | | | below 0.6 GiB | Ran out of RAM at load or on the French case |
| `ministral-3:14b` | | | 0.36 GiB | Disqualified |

- Rejected without running (see the research notes): gpt-oss 20B (reasoning can't be turned off), Phi-4 (16k context), and the 17-22 GB MoEs, including Inkling 2 Mini (too big beside Teams, and weaker outside English).
- The 4B is good enough today for routine drafts, titles and transcript questions. Check exact dates, owners and numbers against the transcript before circulating important minutes. It is also the base model for the planned LoRA specialisation.
