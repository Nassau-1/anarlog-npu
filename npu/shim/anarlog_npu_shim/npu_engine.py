"""In-process adapter for the installed Handy Nemotron OpenVINO export."""

from bisect import bisect_right
from collections import deque
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock
from types import ModuleType

import numpy as np

from .asr import SAMPLE_RATE, Transcript, Word, _sample_count, resolve_prompt_language

_HANDY_APP = "com.nassau.handy.ultra355npu"
_HANDY_SOURCE = "handy-core-ultra-7-355-npu"
_IMPORT_LOCK = Lock()
_GRAPH_NAMES = "encoder_stream", "subsampler_first", "subsampler_step", "predictor", "joint"

_VAD_FRAME_MS = 20
_VAD_FRAME_SAMPLES = (SAMPLE_RATE * _VAD_FRAME_MS) // 1000  # 320 samples (20 ms)
# 1.2 s (was 2.0, changed 2026-11-27): after a quick FR<->EN switch the carried state made
# Nemotron drop the first phrase of the new language. 1.2 s recovers it with equal WER on
# 38 recordings vs Handy (1.89%) and slightly better meeting WER (7.33% vs 7.55%).
# Override with ANARLOG_NPU_SILENCE_RESET_SECONDS.
_SILENCE_RESET_SECONDS = 1.2
_SILENCE_PRE_SECONDS = 0.42
_SILENCE_POST_SECONDS = 0.20
_SILENCE_RMS_THRESHOLD = 20.0


def _installed_model() -> Path:
    for variable in ("LOCALAPPDATA", "APPDATA"):
        if not (data_dir := os.environ.get(variable)):
            continue
        app = Path(data_dir) / _HANDY_APP
        managed = sorted(
            (app / "managed-models").glob("*/verified-manifest.sha256"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for root in [*(marker.parent for marker in managed), app / "nemotron-npu-streaming"]:
            artifact = root / "artifact"
            required = [
                artifact / "metadata.json",
                artifact / "frontend.npz",
                root / "tokenizer" / "tokenizer.json",
                root / "tokenizer" / "processor_config.json",
            ]
            required.extend(artifact / f"{name}.{suffix}" for name in _GRAPH_NAMES for suffix in ("xml", "bin"))
            if all(path.is_file() for path in required):
                return root
    raise FileNotFoundError("Handy's Nemotron streaming export was not found. Set ANARLOG_NPU_MODEL_DIR.")


def _source_module(directory: Path, name: str) -> ModuleType:
    file = directory / f"{name}.py"
    module = ModuleType(f"_anarlog_handy_{name}")
    module.__file__ = str(file)
    # Read the dependency without creating bytecode in the Handy checkout.
    exec(compile(file.read_bytes(), str(file), "exec", dont_inherit=True), vars(module))
    return module


def _load_handy(directory: Path):
    if not all((directory / f"{name}.py").is_file() for name in ("runtime", "stream_runtime", "frontend")):
        raise FileNotFoundError(f"Handy runtime files are missing in {directory}. Set ANARLOG_NPU_RUNTIME_DIR.")
    with _IMPORT_LOCK:
        runtime = _source_module(directory, "runtime")
        # Handy's stream_runtime imports its sibling using an absolute module name.
        previous = sys.modules.get("runtime")
        sys.modules["runtime"] = runtime
        try:
            streaming = _source_module(directory, "stream_runtime")
        finally:
            if previous is None:
                del sys.modules["runtime"]
            else:
                sys.modules["runtime"] = previous
        frontend = _source_module(directory, "frontend")
    return streaming.StreamingRuntime, frontend.Processor


def _timed_runtime(base):
    class TimedRuntime(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.emissions: list[tuple[int, int]] = []

        def transcribe_timed(self, processor, audio, language):
            self.emissions = []
            try:
                text, _ = self.transcribe(processor, audio, language)
                return text, list(self.emissions)
            finally:
                self.emissions = []

        def decode(self, encoded, valid, state=None):
            # Preserve Handy's greedy RNNT transitions and carry the frame
            # index across its streaming encoder groups.
            state = {} if state is None else state
            blank = self.meta["blank"]
            if "values" not in state:
                hidden = np.zeros((self.meta["layers"], 1, self.meta["hidden"]), np.float32)
                prediction_result = self.predictor(
                    [np.array([[blank]], np.int64), hidden, np.zeros_like(hidden)]
                )
                state["values"] = [prediction_result[port].copy() for port in self.predictor.outputs]
                state["frame_offset"] = 0
            prediction, hidden, cell = state["values"]
            offset = state["frame_offset"]
            emissions_out = state.get("emissions")
            tokens = []
            for frame in range(valid):
                for _ in range(self.meta["max_symbols"]):
                    token = int(self.joint([encoded[:, frame:frame + 1], prediction])[0].item())
                    if token == blank:
                        break
                    tokens.append(token)
                    if emissions_out is not None:
                        emissions_out.append((token, offset + frame))
                    else:
                        self.emissions.append((token, offset + frame))
                    result = self.predictor([np.array([[token]], np.int64), hidden, cell])
                    prediction, hidden, cell = [result[port].copy() for port in self.predictor.outputs]
            state["values"] = [prediction, hidden, cell]
            state["frame_offset"] = offset + valid
            return tokens

    return TimedRuntime


def _frame_stride(metadata, processor_config) -> int:
    frontend = processor_config["feature_extractor"]
    if frontend["sampling_rate"] != SAMPLE_RATE:
        raise ValueError("Handy export requires a different sample rate")
    factor, remainder = divmod(metadata["mel_frames"], metadata["encoder_frames"])
    if remainder or factor < 1 or metadata["first_mel_frames"] != (metadata["encoder_frames"] - 1) * factor + 1:
        raise ValueError("Handy export has inconsistent subsampling metadata")
    return frontend["hop_length"] * factor


def _clamp_non_overlapping(words: list[Word], next_start: float | None = None) -> list[Word]:
    """Clamp each word's end so adjacent words never overlap on the same encoder frame."""
    if not words:
        return []
    clamped: list[Word] = []
    for idx, word in enumerate(words):
        limit = words[idx + 1].start if idx + 1 < len(words) else next_start
        end = word.end if limit is None else min(word.end, limit)
        end = max(word.start, end)
        clamped.append(
            word if end == word.end else Word(word.word, word.start, end, word.confidence)
        )
    return clamped


def _speech_segments(
    pcm: np.ndarray,
    *,
    min_silence_s: float,
    pre_s: float,
    post_s: float,
    rms_thresh: float,
) -> list[tuple[int, int]]:
    """Split 1D int16 PCM into active speech segments separated by long low-energy runs."""
    n_frames = len(pcm) // _VAD_FRAME_SAMPLES
    if n_frames == 0:
        return [(0, len(pcm))] if pcm.any() else []
    frames = pcm[: n_frames * _VAD_FRAME_SAMPLES].reshape(n_frames, _VAD_FRAME_SAMPLES).astype(np.float32)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    silent = rms <= rms_thresh
    tail = pcm[n_frames * _VAD_FRAME_SAMPLES :]
    tail_active = bool(
        len(tail) and float(np.sqrt(np.mean(tail.astype(np.float32) ** 2))) > rms_thresh
    )
    if np.all(silent) and not tail_active:
        return []

    min_sil_frames = max(1, int(round(min_silence_s * 1000 / _VAD_FRAME_MS)))
    pre_frames = int(round(pre_s * 1000 / _VAD_FRAME_MS))
    post_frames = int(round(post_s * 1000 / _VAD_FRAME_MS))

    long_silences: list[tuple[int, int]] = []
    sil_start: int | None = None
    for idx, is_sil in enumerate(silent):
        if is_sil and sil_start is None:
            sil_start = idx
        elif not is_sil and sil_start is not None:
            if idx - sil_start >= min_sil_frames:
                long_silences.append((sil_start, idx))
            sil_start = None
    if sil_start is not None and not tail_active and n_frames - sil_start >= min_sil_frames:
        long_silences.append((sil_start, n_frames))

    segments: list[tuple[int, int]] = []
    cur_f = 0
    for s_start, s_end in long_silences:
        if s_start > cur_f:
            seg_end_f = min(s_end, s_start + post_frames)
            segments.append((cur_f * _VAD_FRAME_SAMPLES, seg_end_f * _VAD_FRAME_SAMPLES))
        cur_f = max(s_start, s_end - pre_frames)
    if cur_f < n_frames or tail_active:
        if cur_f >= n_frames or not np.all(silent[cur_f:]) or tail_active:
            segments.append((cur_f * _VAD_FRAME_SAMPLES, len(pcm)))
    return segments


class _WordAssembler:
    """Incrementally turn Nemotron token emissions into non-overlapping Word objects."""

    def __init__(self, engine: "NpuEngine", seg_origin_sample: int) -> None:
        self._engine = engine
        self._seg_origin_sample = seg_origin_sample
        self._pending: list[tuple[int, int]] = []

    def append(self, emissions: list[tuple[int, int]]) -> None:
        special = self._engine._special_ids
        for token, frame in emissions:
            if token not in special:
                self._pending.append((token, frame))

    def _tokenize_pending(self) -> tuple[list[str], list[int], list[int], list[int], str]:
        pieces: list[str] = []
        piece_starts: list[int] = []
        frames: list[int] = []
        token_indices: list[int] = []
        length = 0
        tok = self._engine._processor.tokenizer
        space = self._engine._space
        for idx, (token, frame) in enumerate(self._pending):
            piece = tok.id_to_token(token)
            if piece:
                piece = piece.replace(space, " ")
                piece_starts.append(length)
                pieces.append(piece)
                frames.append(frame)
                token_indices.append(idx)
                length += len(piece)
        return pieces, piece_starts, frames, token_indices, "".join(pieces)

    @property
    def pending_word_start(self) -> float | None:
        """Absolute start time (seconds) of the earliest unfinalized word, if any."""
        if not self._pending:
            return None
        _, piece_starts, frames, _, joined = self._tokenize_pending()
        matches = list(re.finditer(r"\S+", joined))
        if not matches:
            return None
        # Even if a word already has trailing whitespace in `joined`, if it was held
        # back only because its frame end exceeded fed samples, it is still pending.
        first_frame = frames[bisect_right(piece_starts, matches[0].start()) - 1]
        return (self._seg_origin_sample + first_frame * self._engine._frame_samples) / SAMPLE_RATE

    def pop_words(self, seg_total_samples: int, *, flush: bool) -> list[Word]:
        if not self._pending:
            return []
        _, piece_starts, frames, token_indices, joined = self._tokenize_pending()
        matches = list(re.finditer(r"\S+", joined))
        if not matches:
            if flush or (joined and joined[-1].isspace()):
                self._pending.clear()
            return []

        has_open_tail = (not flush) and (not joined[-1].isspace())
        candidates = matches[:-1] if has_open_tail else matches

        frame_samples = self._engine._frame_samples
        ready: list[Word] = []
        keep_match_idx: int | None = len(matches) - 1 if has_open_tail else None

        for idx, match in enumerate(candidates):
            first = frames[bisect_right(piece_starts, match.start()) - 1]
            last = frames[bisect_right(piece_starts, match.end() - 1) - 1]
            start_samp = first * frame_samples
            end_samp = (last + 1) * frame_samples
            if not flush:
                # Hold back any word whose un-clamped end still reaches past fed audio.
                if end_samp > seg_total_samples:
                    keep_match_idx = idx
                    break
            else:
                start_samp = min(start_samp, seg_total_samples)
                end_samp = min(end_samp, seg_total_samples)
            ready.append(
                Word(
                    match.group(),
                    (self._seg_origin_sample + start_samp) / SAMPLE_RATE,
                    (self._seg_origin_sample + end_samp) / SAMPLE_RATE,
                    0.0,
                )
            )

        next_start: float | None = None
        if keep_match_idx is not None:
            open_match = matches[keep_match_idx]
            open_piece_idx = bisect_right(piece_starts, open_match.start()) - 1
            open_first_frame = frames[open_piece_idx]
            next_start = (
                self._seg_origin_sample + open_first_frame * frame_samples
            ) / SAMPLE_RATE
            keep_token_idx = token_indices[open_piece_idx]
            self._pending = self._pending[keep_token_idx:]
        else:
            self._pending.clear()

        return _clamp_non_overlapping(ready, next_start=next_start)


class _SegmentRunner:
    """Incremental 64-frame streaming group runner matching StreamingRuntime bit-for-bit."""

    def __init__(self, engine: "NpuEngine", prompt: np.ndarray, seg_origin_sample: int) -> None:
        self._engine = engine
        self._prompt = prompt
        self._seg_origin_sample = seg_origin_sample
        rt = engine._runtime
        meta = rt.meta
        self._subs = [np.zeros(shape, np.float32) for shape in meta["subsampler_shapes"]]
        self._enc_state = [np.zeros(shape, np.float32) for shape in meta["state_shapes"]]
        self._dec_state: dict = {"emissions": []}
        self._first_mel = meta["first_mel_frames"]
        self._step_mel = meta["mel_frames"]
        self._enc_frames = meta["encoder_frames"]
        self._left = meta["left_context"]
        self._group_index = 0
        self._mel_cursor = 0
        self._enc_decoded = 0
        self._buf_start = 0
        self._prev_sample = np.float32(0.0)
        self._audio_tail = np.empty(0, dtype=np.float32)
        self.seg_total_samples = 0
        self.assembler = _WordAssembler(engine, seg_origin_sample)

    @property
    def min_committed_samples(self) -> int:
        if self._mel_cursor == 0:
            return 0
        return 160 * self._mel_cursor + 96

    def _next_mel_count(self) -> int:
        return self._first_mel if self._group_index == 0 else self._step_mel

    def _signal_from_tail(self, *, pad_right: int = 0) -> tuple[np.ndarray, int]:
        """Compute exact preemphasized signal for `_audio_tail`, matching Processor._frames."""
        tail = self._audio_tail
        sig = tail.copy()
        if len(sig) > 0:
            if self._buf_start == 0:
                if len(sig) > 1:
                    sig[1:] = tail[1:] - np.float32(0.97) * tail[:-1]
                left_pad = 256
            else:
                sig[0] = tail[0] - np.float32(0.97) * self._prev_sample
                if len(sig) > 1:
                    sig[1:] = tail[1:] - np.float32(0.97) * tail[:-1]
                left_pad = 0
        else:
            left_pad = 256 if self._buf_start == 0 else 0
        if left_pad or pad_right:
            sig = np.pad(sig, (left_pad, pad_right))
        return sig, self._buf_start - left_pad

    def _run_group(self, mel_features: np.ndarray, valid_enc: int) -> None:
        rt = self._engine._runtime
        sub = rt.subsamplers[min(self._group_index, 1)]
        sub_result = sub([mel_features, *self._subs])
        hidden, *self._subs = [sub_result[o].copy() for o in sub.outputs]
        mask = (
            self._engine._base_mask
            & (self._engine._k_idx[None, :] >= self._left - min(self._group_index * self._enc_frames, self._left))
        )[None, None]
        enc_result = rt.encoder([hidden, self._prompt, mask, *self._enc_state])
        encoded, *self._enc_state = [enc_result[o].copy() for o in rt.encoder.outputs]
        self._dec_state["emissions"] = []
        rt.decode(encoded, valid_enc, self._dec_state)
        self.assembler.append(self._dec_state["emissions"])
        self._dec_state["emissions"] = []
        self._group_index += 1
        self._enc_decoded += valid_enc

    def append_audio(self, pcm_f32: np.ndarray) -> list[Word]:
        if len(pcm_f32):
            self._audio_tail = (
                pcm_f32.copy()
                if len(self._audio_tail) == 0
                else np.concatenate([self._audio_tail, pcm_f32])
            )
            self.seg_total_samples += len(pcm_f32)

        while True:
            count = self._next_mel_count()
            mel_end = self._mel_cursor + count
            required_samples = 160 * mel_end + 96
            if self.seg_total_samples < required_samples:
                break

            sig, sig_start = self._signal_from_tail(pad_right=0)
            frame_offset = 160 * self._mel_cursor - 256 - sig_start
            needed_sig = (count - 1) * 160 + 512
            windowed = np.lib.stride_tricks.sliding_window_view(
                sig[frame_offset : frame_offset + needed_sig], 512
            )[::160]
            mel = self._engine._processor._features(windowed)
            assert mel.shape == (count, mel.shape[1])

            with self._engine._lock:
                self._run_group(mel[None], self._enc_frames)

            new_buf_start = max(0, 160 * mel_end - 256)
            if new_buf_start > self._buf_start:
                self._prev_sample = np.float32(self._audio_tail[new_buf_start - 1 - self._buf_start])
                self._audio_tail = self._audio_tail[new_buf_start - self._buf_start :]
                self._buf_start = new_buf_start
            self._mel_cursor = mel_end

        return self.assembler.pop_words(self.seg_total_samples, flush=False)

    def trim_unencoded_tail(self, max_seg_samples: int) -> None:
        target = max(self.min_committed_samples, min(self.seg_total_samples, max_seg_samples))
        if target < self.seg_total_samples:
            keep = target - self._buf_start
            self._audio_tail = self._audio_tail[: max(0, keep)]
            self.seg_total_samples = target

    def finish(self) -> list[Word]:
        if self.seg_total_samples == 0:
            return []
        total_valid_mel = self.seg_total_samples // 160
        total_valid_enc = ((total_valid_mel + 1 + 7 + 31) // 32) * 4
        remaining_enc = total_valid_enc - self._enc_decoded
        if remaining_enc > 0:
            sig, sig_start = self._signal_from_tail(pad_right=256)
            total_mel_frames = total_valid_mel + 1
            while self._mel_cursor < total_mel_frames and remaining_enc > 0:
                count = self._next_mel_count()
                avail = min(count, total_mel_frames - self._mel_cursor)
                frame_offset = 160 * self._mel_cursor - 256 - sig_start
                needed_sig = (avail - 1) * 160 + 512
                windowed = np.lib.stride_tricks.sliding_window_view(
                    sig[frame_offset : frame_offset + needed_sig], 512
                )[::160]
                values = self._engine._processor._features(windowed)
                valid = np.arange(self._mel_cursor, self._mel_cursor + len(values)) < total_valid_mel
                values *= valid[:, None]
                mel = np.pad(values, ((0, count - len(values)), (0, 0)))[None]
                valid_enc = min(remaining_enc, self._enc_frames)
                with self._engine._lock:
                    self._run_group(mel, valid_enc)
                remaining_enc -= valid_enc
                self._mel_cursor += count
        return self.assembler.pop_words(self.seg_total_samples, flush=True)


class NpuSession:
    """Stateful streaming ASR session keeping encoder/RNNT caches across feed calls."""

    def __init__(self, engine: "NpuEngine", language: str) -> None:
        self._engine = engine
        self.language = language
        self._prompt = np.array([engine._processor.prompts[language]], np.int64)
        self._min_sil_frames = max(
            1, int(round(engine._silence_reset_seconds * 1000 / _VAD_FRAME_MS))
        )
        self._pre_frames = int(round(engine._silence_pre_seconds * 1000 / _VAD_FRAME_MS))
        self._post_samples = int(round(engine._silence_post_seconds * SAMPLE_RATE))

        self._total_samples = 0
        self._vad_remainder = np.empty(0, dtype="<i2")
        self._runner: _SegmentRunner | None = None
        self._has_speech = False
        self._silent_run = 0
        self._had_long_silence = False
        self._last_active_sample = 0
        self._idle_frames: deque[np.ndarray] = deque()
        self._idle_start_sample = 0
        self._last_emitted_end_s = 0.0

    @property
    def pending_word_start(self) -> float | None:
        if self._runner is None:
            return None
        return self._runner.assembler.pending_word_start

    def _emit_safe(self, words: list[Word]) -> list[Word]:
        if not words:
            return []
        fixed: list[Word] = []
        for word in words:
            start = max(word.start, self._last_emitted_end_s)
            end = max(start, word.end)
            fixed.append(
                word if (start == word.start and end == word.end) else Word(word.word, start, end, word.confidence)
            )
            self._last_emitted_end_s = end
        return fixed

    def _activate_runner(self) -> None:
        if self._runner is not None:
            return
        self._runner = _SegmentRunner(self._engine, self._prompt, self._idle_start_sample)
        if self._idle_frames:
            pre_audio = np.concatenate(list(self._idle_frames)).astype(np.float32) / 32768
            self._idle_frames.clear()
            # Pre-idle buffer cannot trigger emission past seg_total_samples, handled below.
            self._pending_from_activation = self._runner.append_audio(pre_audio)
        else:
            self._pending_from_activation = []

    def _trim_idle(self) -> None:
        if self._had_long_silence or self._silent_run >= self._min_sil_frames:
            self._had_long_silence = True
            while len(self._idle_frames) > self._pre_frames:
                dropped = self._idle_frames.popleft()
                self._idle_start_sample += len(dropped)

    def feed(self, pcm16_mono: bytes) -> list[Word]:
        samples = _sample_count(pcm16_mono, SAMPLE_RATE)
        if samples == 0:
            return []
        pcm = np.frombuffer(pcm16_mono, dtype="<i2")
        if len(self._vad_remainder):
            combined = np.concatenate([self._vad_remainder, pcm])
        else:
            combined = pcm

        n_frames = len(combined) // _VAD_FRAME_SAMPLES
        rem_start = n_frames * _VAD_FRAME_SAMPLES
        self._vad_remainder = combined[rem_start:].copy()
        if n_frames == 0:
            return []

        frames = combined[:rem_start].reshape(n_frames, _VAD_FRAME_SAMPLES)
        rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
        out_words: list[Word] = []

        active_batch: list[np.ndarray] = []

        def flush_active_batch() -> None:
            if not active_batch:
                return
            assert self._runner is not None
            chunk_f32 = np.concatenate(active_batch).astype(np.float32) / 32768
            active_batch.clear()
            out_words.extend(self._runner.append_audio(chunk_f32))

        for idx in range(n_frames):
            frame = frames[idx]
            frame_end_sample = self._total_samples + _VAD_FRAME_SAMPLES
            is_sil = float(rms[idx]) <= self._engine._silence_rms_threshold

            if not self._has_speech:
                if is_sil:
                    self._silent_run += 1
                    self._idle_frames.append(frame.copy())
                    self._trim_idle()
                else:
                    self._has_speech = True
                    self._silent_run = 0
                    self._last_active_sample = frame_end_sample
                    self._activate_runner()
                    if self._pending_from_activation:
                        out_words.extend(self._pending_from_activation)
                        self._pending_from_activation = []
                    active_batch.append(frame)
            else:
                if is_sil:
                    self._silent_run += 1
                    self._idle_frames.append(frame.copy())
                    while len(self._idle_frames) > self._pre_frames:
                        self._idle_frames.popleft()
                    active_batch.append(frame)
                    if self._silent_run >= self._min_sil_frames:
                        flush_active_batch()
                        assert self._runner is not None
                        max_seg = (
                            self._last_active_sample + self._post_samples
                        ) - self._runner._seg_origin_sample
                        self._runner.trim_unencoded_tail(max_seg)
                        out_words.extend(self._runner.finish())
                        self._runner = None
                        self._has_speech = False
                        self._had_long_silence = True
                        self._idle_start_sample = frame_end_sample - sum(
                            len(f) for f in self._idle_frames
                        )
                else:
                    self._silent_run = 0
                    self._idle_frames.clear()
                    self._last_active_sample = frame_end_sample
                    active_batch.append(frame)

            self._total_samples = frame_end_sample

        flush_active_batch()
        return self._emit_safe(out_words)

    def flush(self) -> list[Word]:
        out_words: list[Word] = []
        tail = self._vad_remainder
        self._vad_remainder = np.empty(0, dtype="<i2")
        tail_samples = len(tail)

        if self._runner is not None:
            if tail_samples:
                tail_f32 = tail.astype(np.float32) / 32768
                out_words.extend(self._runner.append_audio(tail_f32))
            out_words.extend(self._runner.finish())
        elif self._idle_frames or tail_samples:
            # Short quiet utterance (< 2.0 s) that never exceeded VAD threshold.
            parts = [*self._idle_frames]
            if tail_samples:
                parts.append(tail)
            pcm = np.concatenate(parts) if len(parts) > 1 else parts[0]
            if (not self._had_long_silence) and pcm.any():
                runner = _SegmentRunner(self._engine, self._prompt, self._idle_start_sample)
                out_words.extend(runner.append_audio(pcm.astype(np.float32) / 32768))
                out_words.extend(runner.finish())

        self._total_samples += tail_samples
        self._runner = None
        self._has_speech = False
        self._silent_run = 0
        self._had_long_silence = False
        self._last_active_sample = self._total_samples
        self._idle_frames.clear()
        self._idle_start_sample = self._total_samples
        return self._emit_safe(out_words)


class NpuEngine:
    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        runtime_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        language: str = "auto",
    ) -> None:
        self._lock = Lock()
        root = model_dir or os.environ.get("ANARLOG_NPU_MODEL_DIR")
        model = Path(root).expanduser() if root else _installed_model()
        source = runtime_dir or os.environ.get("ANARLOG_NPU_RUNTIME_DIR")
        if not source:
            source = Path.home() / "Codex" / "projects" / _HANDY_SOURCE / "experiments" / "nemotron_npu"
        cache = cache_dir or os.environ.get("ANARLOG_NPU_CACHE_DIR")
        if not cache:
            cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "anarlog-npu-shim" / "npu-cache"

        artifact, tokenizer = model / "artifact", model / "tokenizer"
        metadata = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
        if metadata["mode"] != "cached-streaming":
            raise ValueError("The shim requires Handy's cached-streaming Nemotron export")
        processor_config = json.loads((tokenizer / "processor_config.json").read_text(encoding="utf-8"))
        self._frame_samples = _frame_stride(metadata, processor_config)
        self._max_samples = min(metadata["max_samples"], SAMPLE_RATE * 600)
        if self._max_samples < 1:
            raise ValueError("Handy export has an invalid sample limit")
        config = json.loads((tokenizer / "tokenizer.json").read_text(encoding="utf-8"))
        if config["decoder"]["type"] != "Metaspace":
            raise ValueError("Word timing requires the Nemotron Metaspace tokenizer")
        self._space = config["decoder"]["replacement"]
        self._special_ids = {token["id"] for token in config["added_tokens"] if token["special"]}

        base, processor_type = _load_handy(Path(source).expanduser())
        self._processor = processor_type(artifact, tokenizer)
        self._language = self._normalize_language(language)
        self._runtime = _timed_runtime(base)(artifact, Path(cache).expanduser(), device="NPU")

        left = metadata["left_context"]
        frames = metadata["encoder_frames"]
        q = np.arange(frames) + left
        k = np.arange(left + frames)
        distance = q[:, None] // 4 - k[None, :] // 4
        self._base_mask = (distance >= 0) & (distance <= left // 4)
        self._k_idx = k

        self._silence_reset_seconds = float(
            os.environ.get("ANARLOG_NPU_SILENCE_RESET_SECONDS") or _SILENCE_RESET_SECONDS
        )
        self._silence_pre_seconds = _SILENCE_PRE_SECONDS
        self._silence_post_seconds = _SILENCE_POST_SECONDS
        self._silence_rms_threshold = _SILENCE_RMS_THRESHOLD

    @property
    def supported_languages(self) -> dict[str, int]:
        return dict(self._processor.prompts)

    def _normalize_language(self, language: str | None) -> str:
        if language is None:
            return self._language
        resolved = resolve_prompt_language(language, self._processor.prompts)
        if resolved is None:
            raise ValueError(f"Unsupported language: {language}")
        return resolved

    def open_session(self, language: str = "auto", sample_rate: int = SAMPLE_RATE) -> NpuSession:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"ASR requires {SAMPLE_RATE} Hz PCM16 mono")
        resolved = self._normalize_language(language)
        return NpuSession(self, resolved)

    def transcribe(
        self, pcm16_mono: bytes, sample_rate: int = SAMPLE_RATE, *, language: str | None = None
    ) -> Transcript:
        samples = _sample_count(pcm16_mono, sample_rate)
        resolved_language = self._normalize_language(language)
        pcm = np.frombuffer(pcm16_mono, dtype="<i2")
        silence_reset_s = getattr(self, "_silence_reset_seconds", 0.0)
        texts: list[str] = []
        words: list[Word] = []
        with self._lock:
            for offset in range(0, samples, self._max_samples):
                chunk = pcm[offset : offset + self._max_samples]
                if not chunk.any():
                    continue
                if silence_reset_s > 0:
                    segments = _speech_segments(
                        chunk,
                        min_silence_s=silence_reset_s,
                        pre_s=self._silence_pre_seconds,
                        post_s=self._silence_post_seconds,
                        rms_thresh=self._silence_rms_threshold,
                    )
                else:
                    segments = [(0, len(chunk))]
                for seg_start, seg_end in segments:
                    seg = chunk[seg_start:seg_end]
                    if not seg.any():
                        continue
                    audio = seg.astype(np.float32) / 32768
                    text, emissions = self._runtime.transcribe_timed(
                        self._processor, audio, resolved_language
                    )
                    if text := text.strip():
                        texts.append(text)
                        words.extend(
                            self._word_times(text, emissions, offset + seg_start, len(seg))
                        )
        return Transcript(" ".join(texts), _clamp_non_overlapping(words), samples / sample_rate)

    def _word_times(self, text, emissions, offset, samples) -> list[Word]:
        # Retain a character offset and a frame index for each visible piece.
        pieces, piece_starts, frames = [], [], []
        length = 0
        for token, frame in emissions:
            if token in self._special_ids:
                continue
            piece = self._processor.tokenizer.id_to_token(token)
            if piece:
                piece = piece.replace(self._space, " ")
                piece_starts.append(length)
                pieces.append(piece)
                frames.append(frame)
                length += len(piece)
        matches = list(re.finditer(r"\S+", "".join(pieces)))
        if [match.group() for match in matches] != text.split():
            raise RuntimeError("Nemotron token pieces do not match the decoded transcript")
        words = []
        for match in matches:
            first = frames[bisect_right(piece_starts, match.start()) - 1]
            last = frames[bisect_right(piece_starts, match.end() - 1) - 1]
            start = min(first * self._frame_samples, samples)
            end = min((last + 1) * self._frame_samples, samples)
            # The exported joint graph returns token IDs only.
            words.append(Word(match.group(), (offset + start) / SAMPLE_RATE, (offset + end) / SAMPLE_RATE, 0.0))
        return _clamp_non_overlapping(words)
