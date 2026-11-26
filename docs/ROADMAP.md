# Roadmap

## v0: after-recording pipeline (the walkable path)

- [ ] Shim: batch endpoint `POST /v1/listen` (Deepgram prerecorded shape), chunking at 600 s, PCM16 conversion, NPU worker wiring, Deepgram-style JSON response with per-channel results.
- [ ] anarlog on Windows, Transcription pointed at the shim, Intelligence pointed at Ollama (Qwen3 8B Q4 to start).
- [ ] End-to-end test: record 10 min of a real meeting, transcript back in under 30 s, summary generated locally.
- [ ] Acceptance: full pipeline runs with the network cable unplugged (anarlog web search in chat disabled).

## v1: quasi-live

- [ ] Shim: live WebSocket endpoint, 30-60 s slicing, interim/final message shapes.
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

## Open questions for the dev setup

1. Shim language: Python (faster to write, matches `runtime.py`) or Rust (matches anarlog/Handy tooling)?
2. Reuse the frozen Handy NPU worker (framed float32 protocol) or call `runtime.py` directly? Compare cold-start and steady-state cost.
3. Does anarlog's desktop release on Windows expose the Custom base URL exactly as documented, or does the fork need a UI tweak? Verify in `apps/desktop` settings code.
4. Where does the shim live: this repo under `npu/shim/` or its own repo?
5. Word-level timestamps: the NPU runtime currently returns text; how much work is it to expose token timings for accurate seeking?
