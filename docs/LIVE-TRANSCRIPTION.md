# From record-then-insert to true live

Granola shows the transcript as the meeting happens. That is the bar. Current state and the path to get there.

## Current state

The Nemotron 0.6B NPU model is architecturally a streaming model: streaming encoder with explicit, persistent attention/convolution/recurrent states, RNNT predictor and joint, first vs continuing subsampler graphs. The current runtime is record-then-insert: it reads PCM16 until EOF and emits final text. The model card is explicit: "This is record-then-insert, not live captions."

So: the neural architecture supports streaming; the serving code does not emit partials yet.

## v1: stateful ~20 s finals

1. Shim accepts anarlog's live WebSocket (`interim_results=true`) and forwards single supported `language` values (falling back to `auto` for `multi`, multi-language lists, or `detect_language`).
2. Each output channel opens its own `AsrSession` (`engine.open_session`), feeding audio incrementally in 5.12 s streaming encoder groups while keeping subsampler, attention KV/conv, and RNNT predictor caches continuous across slices (resetting on `>= 2.0 s` low-energy silence).
3. Finalized words are emitted as `is_final` results on ~20 s boundaries, cutting at word boundaries and holding back any still-open word so nothing is lost or duplicated across cuts. No interim results in v1: static interims would not advance anarlog's stream progress.

Why 20 s and not the originally planned 30-60 s (decided 2026-11-26): anarlog reconnects when 30 s pass without transcript progress while audio is active (`TRANSCRIPT_PROGRESS_TIMEOUT` in `crates/listener-core/src/actors/listener/stream.rs`). Slice length plus NPU latency must stay under that. Override with `ANARLOG_NPU_SLICE_SECONDS`.

Stop behaviour: on `Finalize`, every channel's remaining audio is sent as normal finals, then exactly one empty `from_finalize: true` result. Native stereo in anarlog expects a single finalize response and stops collecting at the first one, so tagging each channel's flush would drop the second channel's tail.

Measured on the Core Ultra 7 355 NPU (2026-11-26): real-time factor ~0.026, so a 20 s slice costs ~0.5 s of NPU time; warm-cache startup 0.75 s (cold compile ~53 s, once). Word start times come from encoder frames (80 ms stride) and run 0.15-0.55 s late versus the acoustic onset because of RNNT lookahead; no offset is applied.

## v2: true streaming partials

1. Extend the worker to run the streaming graphs incrementally: feed fragments, keep states across fragments within a request (the graphs already expose these states), decode partial hypotheses every N fragments.
2. Emit interim results over the WS with `is_final=false`, finalize on endpoint detection (`speech_final`), matching Deepgram's realtime message shapes so anarlog renders them natively.
3. Endpointing options: energy/VAD-based (anarlog already bundles ONNX VAD models) or RNNT blank-symbol heuristics.

Expected latency: a few seconds behind speech, dominated by fragment size and endpointing conservatism. French/English code-switching mid-sentence is the case to watch.

## Fallback live engine

If NPU streaming proves painful: run live transcription on CPU/iGPU with a streaming whisper.cpp-style engine (whisper.cpp supports Intel GPUs via SYCL/Vulkan), then re-transcribe the full recording on the NPU after the meeting for the high-quality final version. anarlog's "refine after recording" pattern fits this: live text for the moment, NPU text for the record.

## Acceptance targets

- v1: transcript visible during the meeting, lag under 60 s, final full transcript within 30 s of meeting end.
- v2: interim partials within 3-5 s of speech, finals correct against the v0 batch output on the same audio.
