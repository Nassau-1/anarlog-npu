# From record-then-insert to true live

Granola shows the transcript as the meeting happens. That is the bar. Current state and the path to get there.

## Current state

The Nemotron 0.6B NPU model is architecturally a streaming model: streaming encoder with explicit, persistent attention/convolution/recurrent states, RNNT predictor and joint, first vs continuing subsampler graphs. The current runtime is record-then-insert: it reads PCM16 until EOF and emits final text. The model card is explicit: "This is record-then-insert, not live captions."

So: the neural architecture supports streaming; the serving code does not emit partials yet.

## v1: quasi-live (30-60 s slices)

The simple intermediate step, no model changes:

1. Shim accepts anarlog's live WebSocket (`interim_results=true`).
2. Buffer incoming frames; every 30-60 s of audio, run a batch inference on the NPU.
3. Emit completed slices as `is_final` results; optionally emit the in-flight slice as an interim result.

Properties: transcript appears with 30-60 s lag; NPU is idle most of the time (10 min of audio processes in about 10 s, so a 60 s slice costs about 1 s of NPU time); endpointing is trivial. This may be good enough in practice and decides whether v2 is worth the effort.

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
