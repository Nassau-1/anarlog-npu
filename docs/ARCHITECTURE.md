# Architecture

## Components

| Component | Role | Runs on | Source |
| --- | --- | --- | --- |
| anarlog desktop | Capture mic + system audio, memo, transcript view, summaries, chat, local SQLite | CPU | this fork |
| STT shim | Deepgram-compatible localhost server; chunks audio, drives the NPU worker, returns transcript JSON | CPU (localhost only) | new, the only code to write |
| NPU ASR worker | Nemotron 3.5 ASR Streaming 0.6B, five static OpenVINO graphs (FP32), FR/EN/mixed | NPU | [HF model](https://huggingface.co/Nassau-1/nemotron-3.5-asr-streaming-0.6b-intel-npu) + worker from [handy-core-ultra-7-355-npu](https://github.com/Nassau-1/handy-core-ultra-7-355-npu) |
| LLM server | Summaries, titles, chat over transcript + memo | CPU / iGPU | Ollama, LM Studio, llama.cpp, or OpenVINO Model Server |

## Integration point: anarlog's custom transcription provider

anarlog keeps Transcription and Intelligence as two independent settings. Its built-in on-device transcription models (Soniqo Parakeet, Apple Speech, whisper.cpp .bin) are Apple-only. The Windows/Linux path is the **Custom / Deepgram-compatible base URL**: point Settings, Transcription at `http://localhost:<port>/v1` and anarlog talks to the shim exactly as it would talk to Deepgram.

The following is verified against upstream source (`crates/owhisper-client/src/adapter/deepgram_compat/`, `deepgram/`, `url_builder.rs`).

### Batch (after-recording) requests

anarlog sends:

```
POST {api_base}/listen
  ?model=<resolved>
  &channels=<1|2>
  &sample_rate=16000
  &encoding=linear16
  &diarize=true
  &punctuate=true
  &smart_format=true
  &numerals=true
  &filler_words=false
  &mip_opt_out=true
  &language=<fr|en|...>        # when set
Authorization: Token <api_key>
Content-Type: <from file extension>
Accept: application/json
<body: raw audio file>
```

The shim must return a Deepgram prerecorded-style response: `results.channels[].alternatives[]` with `transcript` and `words[]` (word objects carry `word`, `start`, `end`, `speaker` when diarized).

### Live (during-meeting) requests

anarlog opens a WebSocket at `{api_base}/listen` with the same parameters plus `interim_results=true`, `multichannel=true` when 2 channels, `vad_events=false`. Audio arrives as binary linear16 frames at 16 kHz. The shim must emit Deepgram realtime-style JSON messages (`channel.alternatives[0].transcript`, `is_final`, `speech_final`). See [LIVE-TRANSCRIPTION.md](LIVE-TRANSCRIPTION.md).

### Notes on the parameters

- `diarize=true` is always sent. The shim may accept it and return a single speaker until diarization exists, but must not error on it.
- `channels=2` + `multichannel=true` is the good case: anarlog records mic and system audio on separate channels. Remote meetings get clean speaker separation for free: channel 0 is you, channel 1 is everyone else. Transcribe channels independently on the NPU and return per-channel results.
- In-person meetings are single-channel mic: speaker attribution is unsolved locally (see "Diarization" below).
- `mip_opt_out`, `smart_format`, `punctuate`, `numerals`: safe to accept and ignore; punctuation and number formatting can be post-processing.

## The shim

Responsibilities:

1. Accept anarlog's batch POST and live WS.
2. Decode incoming audio to mono 16 kHz PCM16 (ffmpeg or equivalent), preserving channel separation when `channels=2`.
3. Split into chunks of at most 600 seconds (hard limit of the NPU model; longer input is rejected, not truncated).
4. Feed each chunk to the NPU worker. Two protocols already exist, reuse either:
   - `runtime.py --artifact ARTIFACT --model TOKENIZER --cache CACHE`: PCM16 on stdin, UTF-8 text on stdout (from the HF model card).
   - The frozen Handy worker's framed float32 protocol (from the handy fork).
5. Assemble Deepgram-style JSON with per-word or per-chunk timestamps and per-channel mapping.
6. Fail loudly: no silent CPU/GPU/cloud fallback, matching the handy fork's rule.

Estimated size: a few hundred lines (Python FastAPI or Rust axum). No ML code.

## Intelligence (LLM) side

Settings, Intelligence accepts any OpenAI-compatible endpoint. Confirmed upstream: LM Studio, Ollama, Unsloth. By extension any server exposing `/v1/chat/completions` works, including llama.cpp's server or OpenVINO Model Server. Model choices and the fine-tuning plan are in [MODELS.md](MODELS.md).

## Data layout and retention

Everything anarlog stores stays local: SQLite database plus plain files for recordings, exportable to Markdown. Keep raw audio and raw transcripts indefinitely: storage is cheap, and re-running a better future ASR over old meetings is an explicit goal.

## Diarization

The hard open problem for fully local. Current state:

- Remote meetings (channels=2): speaker sides come from channel separation. Solved by construction.
- In-person meetings (one mic, several voices): anarlog ships on-device `wespeaker-embedding-onnx-1` voiceprints and there is a `pyannote` batch adapter in `owhisper-client`. Quality on 3-4 voices in one room is unverified; a first attempt on a real 4-speaker recording did not separate voices reliably. Treat as a research item, not a v0 blocker: v0 labels channels, not people.

## Security and privacy checklist

- Shim binds to 127.0.0.1 only.
- NPU worker has no network path (already true in the handy fork).
- anarlog chat web search uses a hosted endpoint (Exa) even when all models are local: keep it off for sensitive meetings.
- Hosted providers (Anarlog Cloud, Soniox, etc.) stay unconfigured.
