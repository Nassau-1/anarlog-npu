# Anarlog NPU STT Shim

Local Deepgram-compatible HTTP/WebSocket transcription adapter backed by Intel NPU OpenVINO inference.

## Engine

The ASR layer (`anarlog_npu_shim.asr` and `anarlog_npu_shim.npu_engine`) exposes a thread-safe `AsrEngine` contract:

- **`load_engine("npu" | "fake")`** selects either the Intel NPU backend (`NpuEngine`) or the deterministic offline test engine (`FakeEngine`).
- **All five graphs on NPU, no CPU fallback**: `NpuEngine` loads `subsampler_first`, `subsampler_step`, `encoder_stream`, `predictor`, and `joint` from Handy's cached-streaming Nemotron 3.5 ASR 0.6B OpenVINO export (`device="NPU"`) and verifies `EXECUTION_DEVICES` is `NPU` for every graph.
- **Thread-safe serialization & stateful live sessions**: `NpuEngine.transcribe(pcm16_mono, sample_rate=16000, *, language=None)` and `NpuEngine.open_session(language="auto")` acquire an instance lock during NPU calls so concurrent batch/live callers serialize cleanly while each live channel session retains its own subsampler, encoder KV/conv, and RNNT predictor caches across `~20 s` emission cuts.
- **Language forwarding**: single supported languages (`fr`, `en`, `en-US`, regional variants mapped to base or prompt codes) pass through to Nemotron's prompt dictionary; `"multi"`, multiple languages, `detect_language`, or unsupported codes fall back to `"auto"`.
- **Word timestamps from encoder frames**: `NpuEngine` derives the encoder frame stride directly from `metadata.json` and `processor_config.json` (`hop_length * (mel_frames // encoder_frames)` = `160 * 8 = 1280` samples = `80 ms` per frame), maps each emitted Metaspace token piece back to its exact greedy RNNT emission frame, and clamps adjacent word ends to the next word's start so word spans never overlap. No fixed timing offsets are applied.
- **Inputs over 600 s & long silence resets**: buffers exceeding `max_samples` (9,600,000 samples / 600 s at 16 kHz) are split internally into 600 s chunks with sample-accurate `offset / 16000` word timestamps; all-zero chunks are skipped without invoking the NPU, and low-energy silence runs (`>= 2.0 s` below RMS `20`) reset streaming encoder/RNNT state to avoid silence-cache drift.

### Environment Variables

- `ANARLOG_NPU_ENGINE`: `npu` (default) or `fake`.
- `ANARLOG_NPU_MODEL_DIR`: override path to the exported Nemotron streaming model directory (defaults to the installed Handy model under `%LOCALAPPDATA%\com.nassau.handy.ultra355npu`).
- `ANARLOG_NPU_RUNTIME_DIR`: override path to Handy's `experiments/nemotron_npu` runtime directory (`runtime.py`, `stream_runtime.py`, `frontend.py`).
- `ANARLOG_NPU_CACHE_DIR`: OpenVINO compiled blob cache directory (defaults to `%LOCALAPPDATA%\anarlog-npu-shim\npu-cache`).
- `ANARLOG_NPU_GLOSSARY`: set to `off` to disable the bundled French/English finance glossary.
- `ANARLOG_NPU_KEYTERM_THRESHOLD`: maximum fuzzy match score, defaults to `0.18`. Set to `0` for exact keyterm matching only.
- `ANARLOG_NPU_VOCAB_FILE`: optional path to a local UTF-8 vocabulary file outside the repo, with one term per line. Request terms take precedence over file entries.

## Install

Requires Python 3.12+ on Windows 11 with an Intel Core Ultra NPU (driver >= `32.0.100.5540`) and FFmpeg on `PATH` for non-WAV audio decoding.

```powershell
cd npu\shim
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[npu,test]"
```

For offline/fake-engine development only:

```powershell
.\.venv\Scripts\python -m pip install -e ".[test]"
```

## Run

Start the localhost-only (`127.0.0.1`) server:

```powershell
.\.venv\Scripts\python -m anarlog_npu_shim --port 8765
```

Point Anarlog's Custom / Deepgram-compatible transcription base URL to `http://127.0.0.1:8765/v1`.

The batch and WebSocket listen endpoints accept repeated `keyterm` or `keywords` query parameters. A numeric suffix such as `:2` on a legacy `keywords` value is accepted and does not affect the correction score. The shim corrects the recognized words before sending the response. Request and local terms take precedence over exact finance aliases. Fuzzy matching considers up to three adjacent words and requires a near-exact match for common French and English words. A merged word spans the original first start and last end.

## Autostart (Windows 11)

Register a per-user Windows Scheduled Task (`AnarlogNpuShim`) that launches the shim hidden (`pythonw.exe`) at logon with `ANARLOG_NPU_ENGINE=npu` on `127.0.0.1:8765`, restarts on failure, and writes size-capped rotating logs to `%LOCALAPPDATA%\anarlog-npu-shim\logs\shim.log`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\install_autostart.ps1
```

Verify the endpoint is up:

```powershell
Invoke-WebRequest http://127.0.0.1:8765/health
```

To remove the scheduled task and generated launcher (add `-PurgeLogs` to also delete logs):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\uninstall_autostart.ps1
```

## Test & Timing Benchmark

Run the full test suite:

```powershell
.\.venv\Scripts\python -m pytest tests
```

Measure startup time, steady-state latency/RTF, and per-word start error against WAV/TSV fixtures:

```powershell
.\.venv\Scripts\python tools\measure_timing.py $env:ANARLOG_NPU_FIXTURES --repeat 3
```

Fixtures and recordings stay outside the repo. Set `ANARLOG_NPU_FIXTURES` to the folder that holds `english-timing.wav/.tsv` and `french-timing.wav/.tsv`. Fixture-dependent tests skip when it is unset.

## Accuracy on real calls (2026-11-27)

50 real business calls (25 FR, 25 EN, 30.6 h, 10-60 min each, a single mixed audio track), compared against the transcripts of the CRM's cloud recorder. That reference is a proxy, not ground truth. The audio and transcripts are private and are not in this repo; only these aggregates are.

| | WER | Sub | Del | Ins | WER without fillers and repeats |
| --- | --- | --- | --- | --- | --- |
| All | 20.9% | 8.0% | 9.4% | 3.6% | |
| French | 23.2% | 9.5% | 7.7% | 6.1% | 20.1% |
| English | 18.7% | 6.5% | 11.1% | 1.0% | 14.9% |

- Speed: median RTF 0.035, about 2 minutes for a 1-hour call.
- Deletions don't come from the state reset on silence. On the 3 worst English calls, pooled WER is 25.7% with a 1.2 s reset, 25.3% with 2.0 s and 25.0% with none.
- Part of the gap is style: the reference keeps fillers ("um", "uh", "euh") and repeated words, and Nemotron drops them. The rest is mostly crosstalk on the mixed track, names and numbers, and spans the reference itself omits. In anarlog, the mic and system audio reach the shim as separate channels, which avoids most crosstalk.
