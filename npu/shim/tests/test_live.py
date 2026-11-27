"""Tests for the Deepgram-compatible live WebSocket endpoint (/v1/listen)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import threading
import time
from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from anarlog_npu_shim.app import app as shim_app
from anarlog_npu_shim.asr import SAMPLE_RATE, Transcript, Word
from anarlog_npu_shim.live import find_slice_cut_samples, router as live_router


def _pcm16_tone(duration_s: float, amplitude: int = 2000, freq_hz: float = 440.0) -> bytes:
    n = int(round(duration_s * SAMPLE_RATE))
    return b"".join(
        struct.pack("<h", int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE)))
        for i in range(n)
    )


def _pcm16_const(sample_value: int, samples: int) -> bytes:
    return struct.pack("<h", sample_value) * samples


def _interleave(ch0: bytes, ch1: bytes) -> bytes:
    n = min(len(ch0), len(ch1)) // 2
    out = bytearray(n * 4)
    mv0 = memoryview(ch0)
    mv1 = memoryview(ch1)
    out[0::4] = mv0[0 : 2 * n : 2]
    out[1::4] = mv0[1 : 2 * n : 2]
    out[2::4] = mv1[0 : 2 * n : 2]
    out[3::4] = mv1[1 : 2 * n : 2]
    return bytes(out)


class RecordingStubEngine:
    """Deterministic engine that records calls and tags each transcribed slice by channel value."""

    def __init__(self, *, delay_s: float = 0.0, empty_words: bool = False) -> None:
        self.delay_s = delay_s
        self.empty_words = empty_words
        self.calls: list[tuple[int, int]] = []  # (first_sample, sample_count)
        self._lock = threading.Lock()
        self.started_event = threading.Event()
        self.release_event: threading.Event | None = None

    def transcribe(self, pcm16_mono: bytes, sample_rate: int = SAMPLE_RATE) -> Transcript:
        assert sample_rate == SAMPLE_RATE
        assert len(pcm16_mono) % 2 == 0
        samples = len(pcm16_mono) // 2
        first_sample = struct.unpack_from("<h", pcm16_mono)[0] if samples > 0 else 0
        with self._lock:
            self.calls.append((first_sample, samples))
        self.started_event.set()
        if self.release_event is not None:
            self.release_event.wait(timeout=5.0)
        if self.delay_s > 0:
            time.sleep(self.delay_s)

        dur = samples / sample_rate
        label = f"s{first_sample}"
        words = (
            []
            if self.empty_words
            else [
                Word(label, min(0.05, dur * 0.25), min(dur, max(0.1, dur * 0.5)), 0.92),
                Word("end", min(dur, max(0.1, dur * 0.6)), dur, 0.88),
            ]
        )
        return Transcript(f"{label} end", words, dur)


def _make_client(engine, *, slice_seconds: float = 1.0, stop_deadline_seconds: float = 4.5) -> TestClient:
    app = FastAPI()
    app.include_router(live_router)
    app.state.engine = engine
    app.state.slice_seconds = slice_seconds
    app.state.stop_deadline_seconds = stop_deadline_seconds
    return TestClient(app)


def _receive_until_metadata(ws) -> tuple[list[dict], dict]:
    results = []
    while True:
        msg = ws.receive_json()
        if msg["type"] == "Metadata":
            return results, msg
        results.append(msg)


def test_app_includes_live_router(monkeypatch):
    from anarlog_npu_shim import asr

    engine = RecordingStubEngine()
    monkeypatch.setenv("ANARLOG_NPU_ENGINE", "fake")
    monkeypatch.setattr(asr, "load_engine", lambda kind: engine)
    monkeypatch.setattr(shim_app.state, "slice_seconds", 1.0, raising=False)
    with TestClient(shim_app) as client:
        with client.websocket_connect(
            "/v1/listen?encoding=linear16&sample_rate=16000&channels=1&interim_results=true"
            "&model=nova-3&language=en&diarize=true&punctuate=true&smart_format=true"
            "&numerals=true&filler_words=false&mip_opt_out=true&vad_events=false"
        ) as ws:
            ws.send_bytes(_pcm16_const(11, SAMPLE_RATE // 2))
            ws.send_text('{"type":"CloseStream"}')
            results, meta = _receive_until_metadata(ws)

    assert len(results) == 1
    assert results[0]["type"] == "Results"
    assert results[0]["channel_index"] == [0, 1]
    assert meta["channels"] == 1


def test_mono_slice_boundaries_and_timestamp_continuity():
    engine = RecordingStubEngine()
    client = _make_client(engine, slice_seconds=1.0)

    # 2.5 seconds of audio across arbitrary WS frame sizes (including odd byte split)
    pcm = _pcm16_const(7, int(2.5 * SAMPLE_RATE))
    with client.websocket_connect(
        "/v1/listen?encoding=linear16&sample_rate=16000&channels=1&language=en"
    ) as ws:
        # Send odd-byte split across frames to verify sample alignment preservation
        ws.send_bytes(pcm[:1001])
        ws.send_bytes(pcm[1001:])
        ws.send_text('{"type":"CloseStream"}')
        results, meta = _receive_until_metadata(ws)

    assert len(results) == 3
    # Slice 0: [0.0, 1.0), Slice 1: [1.0, 2.0), Slice 2 (flush): [2.0, 2.5)
    assert [r["start"] for r in results] == pytest.approx([0.0, 1.0, 2.0])
    assert [r["duration"] for r in results] == pytest.approx([1.0, 1.0, 0.5])
    for r in results:
        assert r["type"] == "Results"
        assert r["is_final"] is True
        assert r["speech_final"] is True
        assert r["from_finalize"] is False
        assert r["channel_index"] == [0, 1]
        alt = r["channel"]["alternatives"][0]
        assert alt["languages"] == ["en"]
        assert alt["words"][0]["start"] >= r["start"]
        assert alt["words"][-1]["end"] <= r["start"] + r["duration"] + 1e-6

    # Verify timestamp continuity across slices: each word start shifted by slice start
    assert results[1]["channel"]["alternatives"][0]["words"][0]["start"] == pytest.approx(1.05)
    assert results[2]["channel"]["alternatives"][0]["words"][0]["start"] == pytest.approx(2.05)

    assert meta["type"] == "Metadata"
    assert UUID(meta["request_id"]).version == 4
    assert meta["duration"] == pytest.approx(2.5)
    assert meta["channels"] == 1


def test_low_energy_cut_prefers_pause_near_boundary():
    # 30 s target slice with a 5 s search window [25 s, 30 s]:
    # Put speech-level signal everywhere EXCEPT a 200 ms silence pause at 27.5 s.
    speech_before = _pcm16_tone(27.4, amplitude=4000)
    pause = b"\x00" * (int(0.2 * SAMPLE_RATE) * 2)
    speech_after = _pcm16_tone(2.4, amplitude=4000)
    buf = speech_before + pause + speech_after
    assert len(buf) == 30 * SAMPLE_RATE * 2

    cut_samples = find_slice_cut_samples(
        buf,
        target_samples=30 * SAMPLE_RATE,
        sample_rate=SAMPLE_RATE,
        search_window_seconds=5.0,
    )
    cut_sec = cut_samples / SAMPLE_RATE
    assert 27.38 <= cut_sec <= 27.62

    # Uniform constant tone should cut cleanly at exact target_samples
    uniform = _pcm16_tone(30.0, amplitude=3000)
    assert (
        find_slice_cut_samples(
            uniform,
            target_samples=30 * SAMPLE_RATE,
            sample_rate=SAMPLE_RATE,
            search_window_seconds=5.0,
        )
        == 30 * SAMPLE_RATE
    )

    # Low energy early in the slice (outside the last 25% / search window) is ignored
    early_pause = b"\x00" * (2 * SAMPLE_RATE * 2) + _pcm16_tone(28.0, amplitude=4000)
    assert (
        find_slice_cut_samples(
            early_pause,
            target_samples=30 * SAMPLE_RATE,
            sample_rate=SAMPLE_RATE,
            search_window_seconds=5.0,
        )
        == 30 * SAMPLE_RATE
    )


def test_stereo_deinterleaves_mic_and_speaker_independently():
    engine = RecordingStubEngine()
    client = _make_client(engine, slice_seconds=1.0)

    mic = _pcm16_const(101, int(1.25 * SAMPLE_RATE))
    spk = _pcm16_const(-202, int(1.25 * SAMPLE_RATE))
    stereo = _interleave(mic, spk)

    with client.websocket_connect(
        "/v1/listen?encoding=linear16&sample_rate=16000&channels=2&multichannel=true&model=nova-3"
    ) as ws:
        # Split mid-stereo-frame (7 bytes) to verify 4-byte frame reassembly
        ws.send_bytes(stereo[:7])
        ws.send_bytes(stereo[7:])
        ws.send_text('{"type":"CloseStream"}')
        results, meta = _receive_until_metadata(ws)

    by_ch: dict[int, list[dict]] = {0: [], 1: []}
    for r in results:
        assert len(r["channel_index"]) == 2
        assert r["channel_index"][1] == 2
        by_ch[r["channel_index"][0]].append(r)

    assert len(by_ch[0]) == 2
    assert len(by_ch[1]) == 2
    assert by_ch[0][0]["channel"]["alternatives"][0]["transcript"] == "s101 end"
    assert by_ch[1][0]["channel"]["alternatives"][0]["transcript"] == "s-202 end"
    assert [r["start"] for r in by_ch[0]] == pytest.approx([0.0, 1.0])
    assert [r["duration"] for r in by_ch[0]] == pytest.approx([1.0, 0.25])
    assert [r["start"] for r in by_ch[1]] == pytest.approx([0.0, 1.0])
    assert [r["duration"] for r in by_ch[1]] == pytest.approx([1.0, 0.25])
    assert meta["channels"] == 2
    assert meta["duration"] == pytest.approx(1.25)


def test_keepalive_and_finalize_keep_stream_open_then_closestream_flushes():
    engine = RecordingStubEngine()
    client = _make_client(engine, slice_seconds=2.0)

    with client.websocket_connect("/v1/listen?channels=1&sample_rate=16000") as ws:
        ws.send_text('{"type":"KeepAlive"}')
        ws.send_bytes(_pcm16_const(33, int(0.5 * SAMPLE_RATE)))
        ws.send_text('{"type":"KeepAlive"}')
        ws.send_text('{"type":"Finalize"}')

        fin_res = ws.receive_json()
        assert fin_res["type"] == "Results"
        assert fin_res["from_finalize"] is False
        assert fin_res["is_final"] is True
        assert fin_res["speech_final"] is True
        assert fin_res["start"] == pytest.approx(0.0)
        assert fin_res["duration"] == pytest.approx(0.5)
        assert fin_res["channel"]["alternatives"][0]["transcript"] == "s33 end"

        marker = ws.receive_json()
        assert marker["type"] == "Results"
        assert marker["from_finalize"] is True
        assert marker["channel"]["alternatives"][0]["transcript"] == ""

        # Stream stays open after Finalize for additional audio
        ws.send_bytes(_pcm16_const(44, int(0.4 * SAMPLE_RATE)))
        ws.send_text('{"type":"CloseStream"}')
        results, meta = _receive_until_metadata(ws)

    assert len(results) == 1
    assert results[0]["from_finalize"] is False
    assert results[0]["start"] == pytest.approx(0.5)
    assert results[0]["duration"] == pytest.approx(0.4)
    assert results[0]["channel"]["alternatives"][0]["transcript"] == "s44 end"
    assert meta["duration"] == pytest.approx(0.9)


def test_stereo_finalize_sends_both_channels_before_single_marker():
    # Upstream native stereo expects exactly one from_finalize response and stops
    # collecting at it (listener-core stream.rs collect_final_responses), so both
    # channel flushes must arrive before the only from_finalize marker.
    engine = RecordingStubEngine()
    client = _make_client(engine, slice_seconds=5.0)
    mic = _pcm16_const(101, int(0.6 * SAMPLE_RATE))
    spk = _pcm16_const(-202, int(0.6 * SAMPLE_RATE))

    with client.websocket_connect(
        "/v1/listen?encoding=linear16&sample_rate=16000&channels=2&multichannel=true"
    ) as ws:
        ws.send_bytes(_interleave(mic, spk))
        ws.send_text('{"type":"Finalize"}')
        received = []
        while True:
            msg = ws.receive_json()
            received.append(msg)
            if msg.get("from_finalize"):
                break
        ws.send_text('{"type":"CloseStream"}')
        _receive_until_metadata(ws)

    assert sum(1 for m in received if m.get("from_finalize")) == 1
    transcripts = {
        m["channel_index"][0]: m["channel"]["alternatives"][0]["transcript"]
        for m in received[:-1]
    }
    assert transcripts == {0: "s101 end", 1: "s-202 end"}


def test_session_words_never_start_before_their_slice():
    # A word still being decoded at the cut (FakeSession holds back a partial 0.5 s block)
    # must not land in the next slice with a start before that slice.
    from anarlog_npu_shim.asr import FakeEngine

    client = _make_client(FakeEngine(), slice_seconds=1.0)
    pcm = _pcm16_tone(3.3, amplitude=3000)
    with client.websocket_connect("/v1/listen?channels=1&sample_rate=16000") as ws:
        for offset in range(0, len(pcm), 3200):
            ws.send_bytes(pcm[offset : offset + 3200])
        ws.send_text('{"type":"CloseStream"}')
        results, _ = _receive_until_metadata(ws)

    assert results
    prev_end = 0.0
    for r in results:
        assert r["start"] >= prev_end - 1e-6
        for w in r["channel"]["alternatives"][0]["words"]:
            assert r["start"] - 1e-6 <= w["start"] <= w["end"] <= r["start"] + r["duration"] + 1e-6
        prev_end = r["start"] + r["duration"]


def test_empty_finalize_returns_from_finalize_ack_without_waiting():
    engine = RecordingStubEngine()
    client = _make_client(engine, slice_seconds=2.0)

    with client.websocket_connect("/v1/listen?channels=1&sample_rate=16000") as ws:
        ws.send_text('{"type":"Finalize"}')
        ack = ws.receive_json()
        assert ack["type"] == "Results"
        assert ack["from_finalize"] is True
        assert ack["channel"]["alternatives"][0]["transcript"] == ""
        ws.send_text('{"type":"CloseStream"}')
        results, meta = _receive_until_metadata(ws)

    assert results == []
    assert meta["duration"] == 0.0


def test_closestream_flushes_within_stop_deadline():
    # Even with a small inference delay, CloseStream flushes and finishes well under 5s
    engine = RecordingStubEngine(delay_s=0.15)
    client = _make_client(engine, slice_seconds=2.0, stop_deadline_seconds=4.5)

    t0 = time.monotonic()
    with client.websocket_connect("/v1/listen?channels=2&multichannel=true") as ws:
        ws.send_bytes(_interleave(_pcm16_const(10, 4000), _pcm16_const(20, 4000)))
        ws.send_text('{"type":"CloseStream"}')
        results, meta = _receive_until_metadata(ws)
    elapsed = time.monotonic() - t0

    assert len(results) == 2
    assert meta["type"] == "Metadata"
    assert elapsed < 4.5


def test_closestream_respects_hard_stop_deadline_when_engine_stalls():
    release = threading.Event()
    engine = RecordingStubEngine()
    engine.release_event = release
    client = _make_client(engine, slice_seconds=2.0, stop_deadline_seconds=0.25)

    t0 = time.monotonic()
    try:
        with client.websocket_connect("/v1/listen?channels=1") as ws:
            ws.send_bytes(_pcm16_const(9, 1600))
            ws.send_text('{"type":"CloseStream"}')
            msg = ws.receive_json()
            elapsed = time.monotonic() - t0
            assert msg["type"] == "Metadata"
            assert elapsed < 0.8
            release.set()
    finally:
        release.set()


def test_audio_receive_is_not_blocked_by_inflight_transcription():
    release = threading.Event()
    engine = RecordingStubEngine()
    engine.release_event = release
    client = _make_client(engine, slice_seconds=0.5)

    with client.websocket_connect("/v1/listen?channels=1") as ws:
        # Trigger slice 0 transcription, which blocks in worker thread until `release.set()`
        ws.send_bytes(_pcm16_const(1, int(0.5 * SAMPLE_RATE)))
        assert engine.started_event.wait(timeout=2.0)

        # While slice 0 is blocked in engine.transcribe, sending KeepAlive and more audio must not stall
        t0 = time.monotonic()
        ws.send_text('{"type":"KeepAlive"}')
        ws.send_bytes(_pcm16_const(2, int(0.5 * SAMPLE_RATE)))
        send_elapsed = time.monotonic() - t0
        assert send_elapsed < 0.2

        release.set()
        ws.send_text('{"type":"CloseStream"}')
        results, meta = _receive_until_metadata(ws)

    assert [r["start"] for r in results] == pytest.approx([0.0, 0.5])
    assert meta["duration"] == pytest.approx(1.0)


def test_synthesizes_words_when_engine_returns_empty_words():
    engine = RecordingStubEngine(empty_words=True)
    client = _make_client(engine, slice_seconds=1.0)

    with client.websocket_connect("/v1/listen?channels=1&punctuate=false") as ws:
        ws.send_bytes(_pcm16_const(5, SAMPLE_RATE))
        ws.send_text('{"type":"CloseStream"}')
        results, _ = _receive_until_metadata(ws)

    words = results[0]["channel"]["alternatives"][0]["words"]
    assert [w["word"] for w in words] == ["s5", "end"]
    assert words[0]["punctuated_word"] is None
    assert words[0]["start"] == pytest.approx(0.0)
    assert words[1]["start"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "query",
    [
        "encoding=opus",
        "sample_rate=48000",
        "channels=3",
    ],
)
def test_invalid_query_params_emit_error_and_close(query):
    client = _make_client(RecordingStubEngine())
    with client.websocket_connect(f"/v1/listen?{query}") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "Error"
        assert msg["error_code"] == 400


def test_live_uses_stateful_session_and_forwards_language(monkeypatch):
    monkeypatch.setenv("ANARLOG_NPU_LANGUAGE", "client")
    from anarlog_npu_shim.asr import FakeEngine

    engine = FakeEngine()
    client = _make_client(engine, slice_seconds=1.0)
    pcm = _pcm16_const(15, int(2.5 * SAMPLE_RATE))

    with client.websocket_connect("/v1/listen?channels=1&sample_rate=16000&language=fr") as ws:
        ws.send_bytes(pcm[:1001])
        ws.send_bytes(pcm[1001:])
        ws.send_text('{"type":"CloseStream"}')
        results, meta = _receive_until_metadata(ws)

    assert engine.last_language == "fr"
    assert [r["start"] for r in results] == pytest.approx([0.0, 1.0, 2.0])
    assert [r["duration"] for r in results] == pytest.approx([1.0, 1.0, 0.5])
    all_words = [w for r in results for w in r["channel"]["alternatives"][0]["words"]]
    assert [w["word"] for w in all_words] == ["w0", "w1", "w2", "w3", "w4"]
    assert [w["start"] for w in all_words] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])
    assert meta["duration"] == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("query", "expected_lang"),
    [
        ("language=fr", "fr"),
        ("language=multi", "auto"),
        ("language=en&language=fr", "auto"),
        ("language=en-AU", "en"),
        ("language=tl", "auto"),
    ],
)
def test_live_language_mapping_passes_resolved_language_to_session(monkeypatch, query, expected_lang):
    monkeypatch.setenv("ANARLOG_NPU_LANGUAGE", "client")
    opened_languages: list[str] = []

    class LanguageStubEngine:
        supported_languages = {"auto": 101, "en": 0, "fr": 8}

        def transcribe(self, pcm16_mono: bytes, sample_rate: int = SAMPLE_RATE, *, language: str = "auto"):
            raise AssertionError("transcribe should not be called when open_session exists")

        def open_session(self, language: str = "auto", sample_rate: int = SAMPLE_RATE):
            opened_languages.append(language)

            class _Sess:
                def feed(self, pcm: bytes) -> list[Word]:
                    return []

                def flush(self) -> list[Word]:
                    return []

            return _Sess()

    client = _make_client(LanguageStubEngine(), slice_seconds=1.0)
    with client.websocket_connect(f"/v1/listen?channels=1&{query}") as ws:
        ws.send_bytes(_pcm16_const(10, 1600))
        ws.send_text('{"type":"CloseStream"}')
        _receive_until_metadata(ws)

    assert opened_languages == [expected_lang]


def test_live_session_holds_open_word_across_slice_cut_without_loss_or_duplication():
    class OpenWordSession:
        def __init__(self):
            self.total_samples = 0
            self.pending_word_start: float | None = None
            self._held = False

        def feed(self, pcm: bytes) -> list[Word]:
            samples = len(pcm) // 2
            self.total_samples += samples
            if not self._held:
                self._held = True
                self.pending_word_start = 0.85
                return [Word("first", 0.10, 0.80, 0.9)]
            self.pending_word_start = None
            return [Word("bridged", 0.85, 1.35, 0.95)]

        def flush(self) -> list[Word]:
            return [Word("tail", 1.50, 1.75, 0.92)]

    class OpenWordEngine:
        def transcribe(self, pcm16_mono: bytes, sample_rate: int = SAMPLE_RATE):
            raise AssertionError("should use open_session")

        def open_session(self, language: str = "auto", sample_rate: int = SAMPLE_RATE):
            return OpenWordSession()

    client = _make_client(OpenWordEngine(), slice_seconds=1.0)
    pcm = _pcm16_const(22, int(1.8 * SAMPLE_RATE))
    with client.websocket_connect("/v1/listen?channels=1") as ws:
        ws.send_bytes(pcm[: 1 * SAMPLE_RATE * 2])
        ws.send_bytes(pcm[1 * SAMPLE_RATE * 2 :])
        ws.send_text('{"type":"CloseStream"}')
        results, meta = _receive_until_metadata(ws)

    assert len(results) == 2
    assert results[0]["start"] == pytest.approx(0.0)
    assert results[0]["duration"] == pytest.approx(0.825)
    assert results[1]["start"] == pytest.approx(0.825)
    assert results[1]["duration"] == pytest.approx(0.975)

    words_0 = results[0]["channel"]["alternatives"][0]["words"]
    words_1 = results[1]["channel"]["alternatives"][0]["words"]
    assert [w["word"] for w in words_0] == ["first"]
    assert [w["word"] for w in words_1] == ["bridged", "tail"]
    assert words_1[0]["start"] == pytest.approx(0.85)
    assert meta["duration"] == pytest.approx(1.8)


def test_live_session_stereo_finalize_and_resume():
    from anarlog_npu_shim.asr import FakeEngine

    engine = FakeEngine()
    client = _make_client(engine, slice_seconds=5.0)
    mic = _pcm16_const(101, int(0.6 * SAMPLE_RATE))
    spk = _pcm16_const(-202, int(0.6 * SAMPLE_RATE))

    with client.websocket_connect(
        "/v1/listen?encoding=linear16&sample_rate=16000&channels=2&multichannel=true"
    ) as ws:
        ws.send_bytes(_interleave(mic, spk))
        ws.send_text('{"type":"Finalize"}')
        received = []
        while True:
            msg = ws.receive_json()
            received.append(msg)
            if msg.get("from_finalize"):
                break
        ws.send_bytes(_interleave(_pcm16_const(5, int(0.4 * SAMPLE_RATE)), _pcm16_const(6, int(0.4 * SAMPLE_RATE))))
        ws.send_text('{"type":"CloseStream"}')
        after_fin, meta = _receive_until_metadata(ws)

    assert sum(1 for m in received if m.get("from_finalize")) == 1
    by_ch = {m["channel_index"][0]: m for m in received[:-1]}
    assert set(by_ch) == {0, 1}
    assert by_ch[0]["channel"]["alternatives"][0]["transcript"] == "w0 w1"
    assert by_ch[1]["channel"]["alternatives"][0]["transcript"] == "w0 w1"
    assert len(after_fin) == 2
    for m in after_fin:
        assert m["start"] == pytest.approx(0.6)
        assert m["duration"] == pytest.approx(0.4)
        assert m["channel"]["alternatives"][0]["transcript"] == "w2"
    assert meta["duration"] == pytest.approx(1.0)
