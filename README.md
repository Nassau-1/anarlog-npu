# anarlog-npu

> Fully local, Granola-style meeting notes on an Intel Core Ultra laptop. No bot in the call, no cloud in the loop.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%2011-blue)]()
[![Status](https://img.shields.io/badge/status-design%20%2B%20early%20dev-orange)]()
[![Upstream](https://img.shields.io/badge/forked%20from-fastrepl%2Fanarlog-lightgrey)](https://github.com/fastrepl/anarlog)

This fork of [anarlog](https://github.com/fastrepl/anarlog) (the open-source, MIT-licensed Granola alternative) has one goal: run the **entire** meeting-notes pipeline on a single Windows laptop, using the Intel NPU for speech-to-text and a small open-weight LLM for summaries. Nothing leaves the machine.

Target hardware: Lenovo Yoga Slim 7 Ultra 14IPH11, Intel Core Ultra 7 355 (Panther Lake), 32 GB RAM, Windows 11.

## Why

Granola's magic is the experience: it listens without a bot, shows the transcript live, and turns your rough notes into a clean summary. anarlog already delivers that experience and stores everything locally, but its built-in on-device transcription models are Apple-only. This fork closes the Windows gap by plugging in two things that already exist:

- **[nemotron-3.5-asr-streaming-0.6b-intel-npu](https://huggingface.co/Nassau-1/nemotron-3.5-asr-streaming-0.6b-intel-npu)**: NVIDIA's Nemotron 3.5 ASR Streaming 0.6B converted to five static OpenVINO graphs that run entirely on the Intel NPU. French, English and mixed speech validated on the exact target machine. About 10 seconds to transcribe 10 minutes of audio.
- **[handy-core-ultra-7-355-npu](https://github.com/Nassau-1/handy-core-ultra-7-355-npu)**: a Windows fork of Handy with a frozen OpenVINO NPU worker (framed float32 protocol, no silent CPU/GPU fallback, no network path) and Whisper Turbo INT8 NPU as a second engine.

## Architecture

```mermaid
flowchart LR
    A[anarlog desktop<br/>mic + system audio capture<br/>memo, UI, local SQLite] -->|audio, Deepgram API| B[local STT shim<br/>Deepgram-compatible<br/>localhost only]
    B -->|PCM16 chunks, max 600 s| C[NPU ASR worker<br/>Nemotron 0.6B OpenVINO<br/>from handy fork]
    C -->|transcript JSON| B
    B --> A
    A -->|transcript + memo| D[local LLM server<br/>Ollama / LM Studio / llama.cpp<br/>OpenAI-compatible endpoint]
    D -->|summary, title, chat| A
```

- **anarlog** is the shell: capture, memo, transcript view, summaries, chat, local storage. Unchanged.
- **The shim** is the only new code: a small localhost server that speaks Deepgram's API on one side and the NPU worker's protocol on the other. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the exact endpoints and parameters anarlog sends (verified against the upstream source).
- **The LLM** is any OpenAI-compatible local server. Ollama is the default because it is the simplest, not because it is required. See [docs/MODELS.md](docs/MODELS.md).

## What works when

| Milestone | Experience | Status |
| --- | --- | --- |
| v0 | Record, then full transcript + summary in under a minute after the meeting | Specified, not built |
| v1 | Quasi-live transcript (30-60 s slices) during the meeting | Designed |
| v2 | True live transcript (streaming partials, Granola-style) | Designed, see [docs/LIVE-TRANSCRIPTION.md](docs/LIVE-TRANSCRIPTION.md) |
| v3 | Summary model fine-tuned (QLoRA) on your own meeting-note style | Plan in [docs/MODELS.md](docs/MODELS.md) |

Full plan and acceptance criteria: [docs/ROADMAP.md](docs/ROADMAP.md).

## Ground rules

- **Fully local means fully local.** The NPU worker has no network path. anarlog chat's web search sends queries to a hosted endpoint, so it stays off for sensitive meetings.
- **Recordings are kept.** Raw audio and raw transcripts stay on disk, so a better ASR model can reprocess any meeting later.
- **No silent fallbacks.** If the NPU path fails, the error is shown, never a silent switch to CPU or cloud.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, the shim specification (exact Deepgram endpoints and parameters anarlog emits), data flow, diarization story.
- [docs/LIVE-TRANSCRIPTION.md](docs/LIVE-TRANSCRIPTION.md): path from record-then-insert to true live streaming.
- [docs/MODELS.md](docs/MODELS.md): small open-weight LLM candidates, serving options, and the QLoRA fine-tuning plan.
- [docs/ROADMAP.md](docs/ROADMAP.md): milestones, acceptance criteria, open questions.

## Upstream

Forked from [fastrepl/anarlog](https://github.com/fastrepl/anarlog), the privacy-first AI meeting notepad, MIT-licensed. All credit for the application goes to the upstream authors. This fork tracks upstream `main`; the NPU work lives in `docs/` and, once built, in a separate shim repository or a `npu/` directory to keep merges trivial.

## License

MIT, same as upstream. See [LICENSE](LICENSE).
