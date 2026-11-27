# Roadmap

## v0: after-recording pipeline (the walkable path)

- [x] Shim: batch endpoint `POST /v1/listen` (Deepgram prerecorded shape), chunking at 600 s, PCM16 conversion, NPU worker wiring, Deepgram-style JSON response with per-channel results.
- [x] anarlog on Windows (1.4.36, the last Windows build; 2.0 is the GPUI rewrite with no Windows asset yet), Transcription pointed at the shim, Intelligence pointed at Ollama (`qwen3-8b-notes` on the iGPU, see `npu/llm/README.md`). Shim autostart at logon: `npu/shim/tools/install_autostart.ps1`.
- [ ] End-to-end test: record 10 min of a real meeting, transcript back in under 30 s, summary generated locally.
- [ ] Acceptance: full pipeline runs with the network cable unplugged (anarlog web search in chat disabled).

## v1: quasi-live

- [x] Shim: live WebSocket endpoint, ~20 s slicing (must stay under anarlog's 30 s progress timeout; see `LIVE-TRANSCRIPTION.md`), final message shapes.
- [ ] Acceptance: visible transcript during a meeting, lag under 60 s.

## v2: true live

- [ ] Worker: incremental streaming inference with partial hypotheses (model supports it; runtime does not yet).
- [ ] Endpointing, Deepgram realtime message parity.
- [ ] Acceptance: partials within 3-5 s of speech; finals match v0 batch output on the same audio.
- [ ] Fallback if blocked: whisper.cpp-class live engine on iGPU + NPU re-pass after the meeting.

## v3: your style in the model

- [ ] 20-50 (transcript, edited summary) pairs collected.
- [ ] QLoRA adapter on Qwen3 8B (Unsloth, rented GPU), GGUF export, side-by-side eval against the base model.
- [ ] Decision gate: adopt, iterate, or stay on Level 0 (templates + dictionary).

## Standing items

- [ ] Track upstream `fastrepl/anarlog` main; keep fork diff limited to `docs/` and the shim.
- [ ] Diarization research for in-person multi-speaker meetings (wespeaker voiceprints are on-device already; pyannote adapter exists upstream).
- [ ] Evaluate OpenVINO Model Server for NPU/iGPU LLM serving (all-Intel path).
- [ ] Keep raw audio + raw transcripts of every meeting for future ASR reprocessing.

## Dev setup questions (resolved 2026-11-26)

1. Shim language: **Python** (FastAPI). Rejected: Rust, which matches the anarlog tooling but is slower to iterate on and offers no benefit while the NPU runtime is Python/OpenVINO.
2. Worker: **in-process OpenVINO engine** in the shim, built side by side from the Handy runtime code (the installed Handy app is untouched). Warm start 0.75 s, so a separate worker process wasn't needed. Rejected: reusing the frozen Handy worker's framed float32 protocol, which only returns text.
3. Custom base URL: **exposed as documented**. The `custom` STT provider takes a base URL and a free-text model ID, and anarlog appends `/listen`. No UI change is needed.
4. Location: **this repo, `npu/shim/`**, so the fork diff stays limited to `docs/` and the shim.
5. Word timestamps: **real, from encoder frames** (80 ms stride), 0.15-0.55 s late versus the acoustic onset. Good enough for seeking. Word confidence is 0.0 because the exported joint graph outputs argmax IDs only.
