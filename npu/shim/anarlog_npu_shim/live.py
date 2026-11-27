"""Deepgram-compatible live WebSocket transcription endpoint (/v1/listen)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import json
import os
import sys
import time
from typing import Any, Protocol
from uuid import uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .asr import Word, accepts_language_kwarg, resolve_request_language
from .vocab import VocabularyCorrector

SAMPLE_RATE = 16_000
SAMPLE_BYTES = 2
MAX_SLICE_SAMPLES = 600 * SAMPLE_RATE
SESSION_FEED_SAMPLES = 512 * 160  # 5.12 s step matching Nemotron streaming encoder groups
# Upstream reconnects after 30 s without transcript progress
# (listener-core stream.rs TRANSCRIPT_PROGRESS_TIMEOUT), so slice + NPU latency must
# stay well under 30 s.
DEFAULT_SLICE_SECONDS = 20.0
DEFAULT_SEARCH_WINDOW_SECONDS = 5.0
DEFAULT_STOP_DEADLINE_SECONDS = 4.5
ENERGY_FRAME_MS = 20
LOW_ENERGY_RATIO_THRESHOLD = 0.25
LOW_ENERGY_ABS_FLOOR = 100.0

router = APIRouter()


class TranscriptLike(Protocol):
    text: str
    words: list[Word]
    duration: float


class AsrEngine(Protocol):
    def transcribe(self, pcm16_mono: bytes, sample_rate: int = SAMPLE_RATE) -> TranscriptLike:
        ...


@dataclass(frozen=True)
class _WordsTranscript:
    text: str
    words: list[Word]
    duration: float


@dataclass(frozen=True)
class LiveParams:
    model: str
    channels: int
    output_channels: int
    sample_rate: int
    encoding: str
    multichannel: bool
    interim_results: bool
    vad_events: bool
    punctuate: bool
    diarize: bool
    languages: list[str]
    engine_language: str
    slice_seconds: float
    search_window_seconds: float
    stop_deadline_seconds: float
    corrector: VocabularyCorrector


@dataclass
class _QueueItem:
    slice_start_sample: int | None
    pcm16_mono: bytes | None
    from_finalize: bool = False
    flush_session: bool = False
    barrier: asyncio.Event | None = None


@dataclass
class _ChannelState:
    channel_idx: int
    session: Any = None
    buffer: bytearray = field(default_factory=bytearray)
    buffer_start_sample: int = 0
    total_samples: int = 0
    fed_samples: int = 0
    emitted_end_sample: int = 0
    pending_words: list[Word] = field(default_factory=list)
    queue: asyncio.Queue[_QueueItem | None] = field(default_factory=asyncio.Queue)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean query value: {raw!r}")


def _parse_float_setting(raw: str | float | int | None, default: float, name: str) -> float:
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric setting for {name}: {raw!r}") from error
    if value <= 0 or not (value < float("inf")):
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _parse_live_params(websocket: WebSocket, *, supported_languages: Any = None) -> LiveParams:
    qp = websocket.query_params
    state = websocket.app.state

    encoding = (qp.get("encoding") or "linear16").strip().lower()
    if encoding != "linear16":
        raise ValueError(f"Unsupported encoding {encoding!r}; expected 'linear16'")

    sample_rate_raw = qp.get("sample_rate")
    try:
        sample_rate = int(sample_rate_raw) if sample_rate_raw is not None else SAMPLE_RATE
    except ValueError as error:
        raise ValueError(f"Invalid sample_rate: {sample_rate_raw!r}") from error
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Unsupported sample_rate {sample_rate}; ASR requires {SAMPLE_RATE} Hz")

    channels_raw = qp.get("channels")
    try:
        channels = int(channels_raw) if channels_raw is not None else 1
    except ValueError as error:
        raise ValueError(f"Invalid channels: {channels_raw!r}") from error
    if channels == 0:
        channels = 1
    if channels < 1 or channels > 2:
        raise ValueError(f"Unsupported channels {channels}; live endpoint supports 1 or 2 channels")

    multichannel_raw = qp.get("multichannel")
    if multichannel_raw is None:
        multichannel = channels > 1
    else:
        multichannel = _parse_bool(multichannel_raw, channels > 1)
    output_channels = 2 if (channels == 2 and multichannel) else 1

    interim_results = _parse_bool(qp.get("interim_results"), False)
    vad_events = _parse_bool(qp.get("vad_events"), False)
    punctuate = _parse_bool(qp.get("punctuate"), True)
    diarize = _parse_bool(qp.get("diarize"), True)

    model = (qp.get("model") or "nemotron").strip() or "nemotron"

    raw_languages = qp.getlist("language") + qp.getlist("languages")
    raw_detect = qp.getlist("detect_language")
    languages = [
        part.strip()
        for lang in raw_languages
        for part in lang.split(",")
        if part.strip() and part.strip().lower() != "multi"
    ]
    engine_language = resolve_request_language(
        raw_languages, raw_detect, supported=supported_languages
    )

    default_slice = _parse_float_setting(
        getattr(state, "slice_seconds", None) or os.environ.get("ANARLOG_NPU_SLICE_SECONDS"),
        DEFAULT_SLICE_SECONDS,
        "slice_seconds",
    )
    slice_seconds = _parse_float_setting(qp.get("slice_seconds"), default_slice, "slice_seconds")
    max_slice_seconds = MAX_SLICE_SAMPLES / sample_rate
    if slice_seconds > max_slice_seconds:
        raise ValueError(f"slice_seconds cannot exceed {max_slice_seconds:.0f} s")

    default_search = _parse_float_setting(
        getattr(state, "search_window_seconds", None)
        or os.environ.get("ANARLOG_NPU_SEARCH_WINDOW_SECONDS"),
        DEFAULT_SEARCH_WINDOW_SECONDS,
        "search_window_seconds",
    )
    search_window_seconds = _parse_float_setting(
        qp.get("search_window_seconds"), default_search, "search_window_seconds"
    )

    default_deadline = _parse_float_setting(
        getattr(state, "stop_deadline_seconds", None)
        or os.environ.get("ANARLOG_NPU_STOP_DEADLINE_SECONDS"),
        DEFAULT_STOP_DEADLINE_SECONDS,
        "stop_deadline_seconds",
    )
    stop_deadline_seconds = _parse_float_setting(
        qp.get("stop_deadline_seconds"), default_deadline, "stop_deadline_seconds"
    )

    return LiveParams(
        model=model,
        channels=channels,
        output_channels=output_channels,
        sample_rate=sample_rate,
        encoding=encoding,
        multichannel=multichannel,
        interim_results=interim_results,
        vad_events=vad_events,
        punctuate=punctuate,
        diarize=diarize,
        languages=languages,
        engine_language=engine_language,
        slice_seconds=slice_seconds,
        search_window_seconds=search_window_seconds,
        stop_deadline_seconds=stop_deadline_seconds,
        corrector=VocabularyCorrector.from_query(qp),
    )


def _pcm16_int16_view(pcm16_mono: bytes | bytearray) -> memoryview:
    if sys.byteorder == "little":
        return memoryview(pcm16_mono).cast("h")
    from array import array

    arr = array("h")
    arr.frombytes(pcm16_mono)
    return memoryview(arr)


def find_slice_cut_samples(
    pcm16_mono: bytes | bytearray,
    target_samples: int,
    sample_rate: int = SAMPLE_RATE,
    search_window_seconds: float = DEFAULT_SEARCH_WINDOW_SECONDS,
) -> int:
    """Choose a cut sample count <= target_samples, preferring a low-energy pause near the boundary."""
    total_samples = len(pcm16_mono) // SAMPLE_BYTES
    if total_samples < target_samples:
        return 0

    target_samples = min(target_samples, MAX_SLICE_SAMPLES)
    frame_samples = max(1, (sample_rate * ENERGY_FRAME_MS) // 1000)
    max_window = max(0, target_samples // 4)
    window_samples = min(int(round(search_window_seconds * sample_rate)), max_window)
    if window_samples < 2 * frame_samples:
        return target_samples

    search_start = target_samples - window_samples
    samples_view = _pcm16_int16_view(pcm16_mono[: target_samples * SAMPLE_BYTES])
    stride = max(1, frame_samples // 64)

    min_energy: float | None = None
    max_energy = 0.0
    min_cut = target_samples

    for pos in range(search_start, target_samples - frame_samples + 1, frame_samples):
        frame = samples_view[pos : pos + frame_samples : stride]
        if not frame:
            continue
        energy = sum(sample * sample for sample in frame) / len(frame)
        if energy > max_energy:
            max_energy = energy
        if min_energy is None or energy < min_energy:
            min_energy = energy
            min_cut = min(target_samples, pos + frame_samples // 2)

    if max_energy <= LOW_ENERGY_ABS_FLOOR or min_energy is None:
        return target_samples
    if min_energy <= max_energy * LOW_ENERGY_RATIO_THRESHOLD:
        return max(1, min_cut)
    return target_samples


def _deinterleave_stereo(aligned_pcm16: bytes | bytearray) -> tuple[bytes, bytes]:
    mv = memoryview(aligned_pcm16)
    half_len = len(aligned_pcm16) // 2
    ch0 = bytearray(half_len)
    ch1 = bytearray(half_len)
    ch0[0::2] = mv[0::4]
    ch0[1::2] = mv[1::4]
    ch1[0::2] = mv[2::4]
    ch1[1::2] = mv[3::4]
    return bytes(ch0), bytes(ch1)


def _mix_stereo_to_mono(aligned_pcm16: bytes | bytearray) -> bytes:
    from array import array

    samples = _pcm16_int16_view(aligned_pcm16)
    mixed = array("h", ((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples), 2)))
    if sys.byteorder != "little":
        mixed.byteswap()
    return mixed.tobytes()


def _synthetic_words(
    text: str,
    slice_start: float,
    slice_duration: float,
    *,
    punctuate: bool,
    language: str | None,
) -> list[dict[str, Any]]:
    tokens = [token for token in text.split() if token]
    count = len(tokens)
    if count == 0 or slice_duration <= 0.0:
        return []
    words: list[dict[str, Any]] = []
    for idx, token in enumerate(tokens):
        word_start = slice_start + (idx / count) * slice_duration
        if idx + 1 == count:
            word_end = max(word_start + 0.05, slice_start + slice_duration - 0.1)
        else:
            word_end = slice_start + ((idx + 1) / count) * slice_duration
        words.append(
            {
                "word": token,
                "start": word_start,
                "end": word_end,
                "confidence": 1.0,
                "speaker": None,
                "punctuated_word": token if punctuate else None,
                "language": language,
            }
        )
    return words


def _build_results_payload(
    *,
    transcript: TranscriptLike,
    slice_start_sample: int,
    slice_sample_count: int,
    params: LiveParams,
    channel_idx: int,
    from_finalize: bool,
    request_id: str,
    model_uuid: str,
    started_unix_millis: int,
    word_offset_s: float | None = None,
) -> dict[str, Any]:
    slice_start = slice_start_sample / params.sample_rate
    slice_duration = slice_sample_count / params.sample_rate
    offset = slice_start if word_offset_s is None else word_offset_s
    text = transcript.text.strip()
    primary_language = params.languages[0] if len(params.languages) == 1 else None

    corrected = params.corrector.correct_words(transcript.words)
    if corrected != transcript.words:
        text = " ".join(word.word for word in corrected)
    if corrected:
        words_out = []
        for word in corrected:
            w_start = offset + float(word.start)
            w_end = max(w_start, offset + float(word.end))
            words_out.append(
                {
                    "word": word.word,
                    "start": w_start,
                    "end": w_end,
                    "confidence": float(word.confidence),
                    "speaker": None,
                    "punctuated_word": word.word if params.punctuate else None,
                    "language": primary_language,
                }
            )
    else:
        words_out = _synthetic_words(
            text,
            slice_start,
            slice_duration,
            punctuate=params.punctuate,
            language=primary_language,
        )

    confidence = (
        sum(word["confidence"] for word in words_out) / len(words_out) if words_out else 0.0
    )

    return {
        "type": "Results",
        "start": slice_start,
        "duration": slice_duration,
        "is_final": True,
        "speech_final": True,
        "from_finalize": from_finalize,
        "channel": {
            "alternatives": [
                {
                    "transcript": text,
                    "words": words_out,
                    "confidence": confidence,
                    "languages": list(params.languages),
                }
            ]
        },
        "metadata": {
            "request_id": request_id,
            "model_info": {
                "name": params.model,
                "version": "1.0",
                "arch": "npu-shim",
            },
            "model_uuid": model_uuid,
            "extra": {
                "started_unix_millis": started_unix_millis,
            },
        },
        "channel_index": [channel_idx, params.output_channels],
    }


def _build_empty_finalize_payload(
    *,
    params: LiveParams,
    duration: float,
    request_id: str,
    model_uuid: str,
    started_unix_millis: int,
) -> dict[str, Any]:
    return {
        "type": "Results",
        "start": duration,
        "duration": 0.0,
        "is_final": True,
        "speech_final": True,
        "from_finalize": True,
        "channel": {
            "alternatives": [
                {
                    "transcript": "",
                    "words": [],
                    "confidence": 0.0,
                    "languages": list(params.languages),
                }
            ]
        },
        "metadata": {
            "request_id": request_id,
            "model_info": {
                "name": params.model,
                "version": "1.0",
                "arch": "npu-shim",
            },
            "model_uuid": model_uuid,
            "extra": {
                "started_unix_millis": started_unix_millis,
            },
        },
        "channel_index": [0, params.output_channels],
    }


def _build_metadata_payload(
    *,
    request_id: str,
    duration: float,
    channels: int,
) -> dict[str, Any]:
    return {
        "type": "Metadata",
        "request_id": request_id,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "duration": duration,
        "channels": channels,
    }


def _build_error_payload(error_code: int | None, error_message: str) -> dict[str, Any]:
    return {
        "type": "Error",
        "error_code": error_code,
        "error_message": error_message,
        "provider": "anarlog-npu",
    }


def _open_channel_session(open_session, language: str, sample_rate: int):
    try:
        sig = inspect.signature(open_session)
    except (TypeError, ValueError):
        return open_session(language)
    kwargs: dict[str, Any] = {}
    if "language" in sig.parameters:
        kwargs["language"] = language
    if "sample_rate" in sig.parameters:
        kwargs["sample_rate"] = sample_rate
    if kwargs:
        return open_session(**kwargs)
    return open_session(language)


@router.websocket("/v1/listen")
async def listen_ws(websocket: WebSocket) -> None:
    """Accept a Deepgram-compatible live WebSocket audio stream."""
    await websocket.accept()

    engine: AsrEngine | None = getattr(websocket.app.state, "engine", None)
    if engine is None:
        try:
            _parse_live_params(websocket)
        except ValueError as error:
            await _send_json_best_effort(
                websocket, asyncio.Lock(), _build_error_payload(400, str(error))
            )
            await _close_best_effort(websocket, code=1008, reason=str(error)[:120])
            return
        msg = "ASR engine is not initialized"
        await _send_json_best_effort(websocket, asyncio.Lock(), _build_error_payload(503, msg))
        await _close_best_effort(websocket, code=1011, reason=msg)
        return

    try:
        params = _parse_live_params(
            websocket, supported_languages=getattr(engine, "supported_languages", None)
        )
    except ValueError as error:
        await _send_json_best_effort(
            websocket, asyncio.Lock(), _build_error_payload(400, str(error))
        )
        await _close_best_effort(websocket, code=1008, reason=str(error)[:120])
        return

    request_id = str(uuid4())
    model_uuid = str(uuid4())
    started_unix_millis = int(time.time() * 1000)
    send_lock = asyncio.Lock()
    ws_closed = False
    target_samples = min(
        MAX_SLICE_SAMPLES, max(1, int(round(params.slice_seconds * params.sample_rate)))
    )
    open_session = getattr(engine, "open_session", None)
    pass_transcribe_language = accepts_language_kwarg(engine.transcribe)
    feed_samples = min(target_samples, SESSION_FEED_SAMPLES)

    channels_state = [
        _ChannelState(
            channel_idx=idx,
            session=(
                _open_channel_session(open_session, params.engine_language, params.sample_rate)
                if open_session is not None
                else None
            ),
        )
        for idx in range(params.output_channels)
    ]
    pending_input_bytes = bytearray()
    input_frame_bytes = params.channels * SAMPLE_BYTES

    async def send_json_safe(payload: dict[str, Any]) -> bool:
        nonlocal ws_closed
        if ws_closed:
            return False
        async with send_lock:
            if ws_closed:
                return False
            try:
                await websocket.send_json(payload)
                return True
            except (WebSocketDisconnect, RuntimeError, OSError):
                ws_closed = True
                return False

    async def emit_session_window(ch: _ChannelState, cut_sample: int) -> None:
        words_out = list(ch.pending_words)
        ch.pending_words.clear()
        start_sample = ch.emitted_end_sample
        if words_out:
            # Safety net: a window never starts after its first word (a word decoded
            # late can begin before the previous cut).
            first_word_sample = int(round(float(words_out[0].start) * params.sample_rate))
            start_sample = min(start_sample, max(0, first_word_sample))
        sample_count = max(0, cut_sample - start_sample)
        ch.emitted_end_sample = cut_sample
        if not words_out:
            return
        transcript = _WordsTranscript(
            text=" ".join(word.word for word in words_out),
            words=words_out,
            duration=sample_count / params.sample_rate,
        )
        payload = _build_results_payload(
            transcript=transcript,
            slice_start_sample=start_sample,
            slice_sample_count=sample_count,
            params=params,
            channel_idx=ch.channel_idx,
            # Never tag channel flushes as from_finalize: upstream
            # (listener-core stream.rs collect_final_responses) stops
            # collecting at the first from_finalize response and the
            # native-stereo handle expects only one. A single closing
            # marker is sent after every channel has flushed instead.
            from_finalize=False,
            request_id=request_id,
            model_uuid=model_uuid,
            started_unix_millis=started_unix_millis,
            word_offset_s=0.0,
        )
        await send_json_safe(payload)

    async def channel_worker(ch: _ChannelState) -> None:
        while True:
            item = await ch.queue.get()
            if item is None:
                ch.queue.task_done()
                break

            try:
                if ch.session is not None:
                    if item.pcm16_mono:
                        new_words = await asyncio.to_thread(ch.session.feed, item.pcm16_mono)
                        ch.pending_words.extend(new_words)
                        ch.fed_samples += len(item.pcm16_mono) // SAMPLE_BYTES

                    if item.flush_session:
                        flushed_words = await asyncio.to_thread(ch.session.flush)
                        ch.pending_words.extend(flushed_words)
                        if ch.pending_words:
                            await emit_session_window(ch, ch.fed_samples)
                        else:
                            ch.emitted_end_sample = ch.fed_samples
                    elif ch.fed_samples - ch.emitted_end_sample >= target_samples:
                        if ch.pending_words:
                            pending_start = getattr(ch.session, "pending_word_start", None)
                            last_word_end = int(
                                round(float(ch.pending_words[-1].end) * params.sample_rate)
                            )
                            if pending_start is not None:
                                pending_sample = min(
                                    ch.fed_samples, int(round(pending_start * params.sample_rate))
                                )
                                if pending_sample > last_word_end:
                                    cut_sample = max(
                                        ch.emitted_end_sample,
                                        (last_word_end + pending_sample) // 2,
                                    )
                                else:
                                    cut_sample = max(ch.emitted_end_sample, last_word_end)
                            else:
                                # No hint about the word still being decoded: audio after
                                # the last completed word may still produce a word, so cut
                                # there rather than at the end of the fed audio.
                                cut_sample = max(ch.emitted_end_sample, last_word_end)
                            await emit_session_window(ch, cut_sample)
                        else:
                            ch.emitted_end_sample = ch.fed_samples
                elif item.pcm16_mono:
                    slice_bytes = item.pcm16_mono
                    slice_samples = len(slice_bytes) // SAMPLE_BYTES
                    if pass_transcribe_language:
                        transcript = await asyncio.to_thread(
                            engine.transcribe,
                            slice_bytes,
                            params.sample_rate,
                            language=params.engine_language,
                        )
                    else:
                        transcript = await asyncio.to_thread(
                            engine.transcribe, slice_bytes, params.sample_rate
                        )
                    if transcript.text.strip() or transcript.words:
                        payload = _build_results_payload(
                            transcript=transcript,
                            slice_start_sample=item.slice_start_sample or 0,
                            slice_sample_count=slice_samples,
                            params=params,
                            channel_idx=ch.channel_idx,
                            from_finalize=False,
                            request_id=request_id,
                            model_uuid=model_uuid,
                            started_unix_millis=started_unix_millis,
                        )
                        await send_json_safe(payload)
            except Exception as error:
                await send_json_safe(_build_error_payload(500, f"Transcription failed: {error}"))
                raise
            finally:
                if item.barrier is not None:
                    item.barrier.set()
                ch.queue.task_done()

    def enqueue_ready_slices(ch: _ChannelState) -> None:
        if ch.session is not None:
            feed_bytes = feed_samples * SAMPLE_BYTES
            while len(ch.buffer) >= feed_bytes:
                chunk = bytes(ch.buffer[:feed_bytes])
                del ch.buffer[:feed_bytes]
                ch.queue.put_nowait(
                    _QueueItem(
                        slice_start_sample=ch.buffer_start_sample,
                        pcm16_mono=chunk,
                        from_finalize=False,
                    )
                )
                ch.buffer_start_sample += feed_samples
            return

        target_bytes = target_samples * SAMPLE_BYTES
        while len(ch.buffer) >= target_bytes:
            cut_samples = find_slice_cut_samples(
                ch.buffer,
                target_samples=target_samples,
                sample_rate=params.sample_rate,
                search_window_seconds=params.search_window_seconds,
            )
            cut_bytes = cut_samples * SAMPLE_BYTES
            slice_bytes = bytes(ch.buffer[:cut_bytes])
            del ch.buffer[:cut_bytes]
            ch.queue.put_nowait(
                _QueueItem(
                    slice_start_sample=ch.buffer_start_sample,
                    pcm16_mono=slice_bytes,
                    from_finalize=False,
                )
            )
            ch.buffer_start_sample += cut_samples

    def enqueue_channel_flush(
        ch: _ChannelState, *, from_finalize: bool, barrier: asyncio.Event | None = None
    ) -> None:
        max_bytes = MAX_SLICE_SAMPLES * SAMPLE_BYTES
        if not ch.buffer:
            if barrier is not None or (ch.session is not None and ch.total_samples > 0):
                ch.queue.put_nowait(
                    _QueueItem(
                        slice_start_sample=ch.buffer_start_sample,
                        pcm16_mono=None,
                        from_finalize=from_finalize,
                        flush_session=(ch.session is not None),
                        barrier=barrier,
                    )
                )
            return

        total_buf_bytes = len(ch.buffer)
        offset = 0
        while offset < total_buf_bytes:
            chunk = bytes(ch.buffer[offset : offset + max_bytes])
            chunk_samples = len(chunk) // SAMPLE_BYTES
            is_last = offset + max_bytes >= total_buf_bytes
            ch.queue.put_nowait(
                _QueueItem(
                    slice_start_sample=ch.buffer_start_sample,
                    pcm16_mono=chunk,
                    from_finalize=from_finalize,
                    flush_session=(ch.session is not None and is_last),
                    barrier=barrier if is_last else None,
                )
            )
            ch.buffer_start_sample += chunk_samples
            offset += max_bytes
        ch.buffer.clear()

    def append_pcm16(data: bytes) -> None:
        if not data:
            return
        pending_input_bytes.extend(data)
        usable_bytes = (len(pending_input_bytes) // input_frame_bytes) * input_frame_bytes
        if usable_bytes == 0:
            return
        aligned = bytes(pending_input_bytes[:usable_bytes])
        del pending_input_bytes[:usable_bytes]

        if params.channels == 1:
            ch = channels_state[0]
            ch.buffer.extend(aligned)
            ch.total_samples += len(aligned) // SAMPLE_BYTES
            enqueue_ready_slices(ch)
        elif params.output_channels == 2:
            ch0_bytes, ch1_bytes = _deinterleave_stereo(aligned)
            for ch, mono_bytes in zip(channels_state, (ch0_bytes, ch1_bytes)):
                ch.buffer.extend(mono_bytes)
                ch.total_samples += len(mono_bytes) // SAMPLE_BYTES
                enqueue_ready_slices(ch)
        else:
            mono_bytes = _mix_stereo_to_mono(aligned)
            ch = channels_state[0]
            ch.buffer.extend(mono_bytes)
            ch.total_samples += len(mono_bytes) // SAMPLE_BYTES
            enqueue_ready_slices(ch)

    workers = [asyncio.create_task(channel_worker(ch)) for ch in channels_state]

    async def flush_and_wait(*, from_finalize: bool, close_workers: bool) -> None:
        barriers: list[asyncio.Event] = []
        for ch in channels_state:
            barrier = None if close_workers else asyncio.Event()
            if barrier is not None:
                barriers.append(barrier)
            enqueue_channel_flush(ch, from_finalize=from_finalize, barrier=barrier)
            if close_workers:
                ch.queue.put_nowait(None)

        if close_workers:
            done, pending = await asyncio.wait(workers, timeout=params.stop_deadline_seconds)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if not task.cancelled():
                    task.exception()
        elif barriers:
            await asyncio.wait_for(
                asyncio.gather(*(b.wait() for b in barriers)),
                timeout=params.stop_deadline_seconds,
            )
            # Exactly one from_finalize marker per Finalize, after all channels flushed.
            if from_finalize:
                duration = max(
                    (ch.total_samples / params.sample_rate for ch in channels_state), default=0.0
                )
                await send_json_safe(
                    _build_empty_finalize_payload(
                        params=params,
                        duration=duration,
                        request_id=request_id,
                        model_uuid=model_uuid,
                        started_unix_millis=started_unix_millis,
                    )
                )

    should_send_metadata = False
    close_code = 1000

    try:
        while True:
            # Fail fast if any worker raised an unhandled engine error.
            for task in workers:
                if task.done() and not task.cancelled() and task.exception() is not None:
                    raise task.exception()  # type: ignore[misc]

            message = await websocket.receive()
            msg_type = message.get("type")

            if msg_type == "websocket.disconnect":
                ws_closed = True
                break

            if (raw_bytes := message.get("bytes")) is not None:
                append_pcm16(raw_bytes)
                continue

            if (raw_text := message.get("text")) is not None:
                try:
                    payload = json.loads(raw_text)
                except json.JSONDecodeError:
                    await send_json_safe(
                        _build_error_payload(400, "unsupported websocket text payload")
                    )
                    close_code = 1008
                    break

                if not isinstance(payload, dict):
                    await send_json_safe(
                        _build_error_payload(400, "unsupported websocket text payload")
                    )
                    close_code = 1008
                    break

                ctrl_type = payload.get("type")
                if ctrl_type == "KeepAlive":
                    continue
                if ctrl_type == "Finalize":
                    try:
                        await flush_and_wait(from_finalize=True, close_workers=False)
                    except asyncio.TimeoutError:
                        await send_json_safe(
                            _build_error_payload(504, "Finalize exceeded stop deadline")
                        )
                    continue
                if ctrl_type in ("CloseStream", "end"):
                    should_send_metadata = True
                    break

                await send_json_safe(
                    _build_error_payload(400, "unsupported websocket text payload")
                )
                close_code = 1008
                break
    except WebSocketDisconnect:
        ws_closed = True
    except Exception:
        close_code = 1011
    finally:
        await flush_and_wait(from_finalize=False, close_workers=True)
        if should_send_metadata and not ws_closed:
            total_duration = max(
                (ch.total_samples / params.sample_rate for ch in channels_state), default=0.0
            )
            await send_json_safe(
                _build_metadata_payload(
                    request_id=request_id,
                    duration=total_duration,
                    channels=params.output_channels,
                )
            )
        if not ws_closed:
            await _close_best_effort(websocket, code=close_code)


async def _send_json_best_effort(
    websocket: WebSocket, lock: asyncio.Lock, payload: dict[str, Any]
) -> None:
    async with lock:
        try:
            await websocket.send_json(payload)
        except (WebSocketDisconnect, RuntimeError, OSError):
            pass


async def _close_best_effort(
    websocket: WebSocket, *, code: int = 1000, reason: str | None = None
) -> None:
    try:
        if reason:
            await websocket.close(code=code, reason=reason)
        else:
            await websocket.close(code=code)
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass
