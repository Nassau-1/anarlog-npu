from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from threading import Lock
import time
import wave

import pytest

from anarlog_npu_shim.asr import SAMPLE_RATE, Transcript, Word, load_engine
from anarlog_npu_shim.npu_engine import NpuEngine, _frame_stride

# Timing fixtures (english-timing.wav/.tsv, french-timing.wav/.tsv) live outside the
# repo; point ANARLOG_NPU_FIXTURES at their folder. Fixture tests skip when unset.
FIXTURE_DIR = Path(os.environ.get("ANARLOG_NPU_FIXTURES", "") or "__no_fixture_dir__")


def _npu_available() -> bool:
    try:
        import openvino as ov

        if "NPU" not in ov.Core().available_devices:
            return False
        from anarlog_npu_shim.npu_engine import _installed_model

        root = os.environ.get("ANARLOG_NPU_MODEL_DIR")
        if root:
            return Path(root).expanduser().is_dir()
        _installed_model()
        return True
    except Exception:
        return False


def test_frame_stride_derives_from_model_config_and_rejects_mismatch():
    metadata = {"mel_frames": 512, "encoder_frames": 64, "first_mel_frames": 505}
    processor_config = {"feature_extractor": {"sampling_rate": 16000, "hop_length": 160}}
    assert _frame_stride(metadata, processor_config) == 1280

    with pytest.raises(ValueError, match="sample rate"):
        _frame_stride(metadata, {"feature_extractor": {"sampling_rate": 8000, "hop_length": 160}})

    with pytest.raises(ValueError, match="subsampling metadata"):
        _frame_stride(
            {"mel_frames": 512, "encoder_frames": 64, "first_mel_frames": 512},
            processor_config,
        )


def test_word_times_maps_encoder_frames_and_chunks_over_600s():
    class FakeTokenizer:
        def __init__(self, tokens):
            self._tokens = tokens

        def id_to_token(self, token_id):
            return self._tokens.get(token_id)

    class FakeProcessor:
        def __init__(self, tokens):
            self.tokenizer = FakeTokenizer(tokens)

    class FakeRuntime:
        def __init__(self):
            self.calls = []
            self.active = 0
            self.max_active = 0

        def transcribe_timed(self, processor, audio, language):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                self.calls.append((len(audio), language))
                time.sleep(0.02)
                # Tokens: <en-US> (special), '▁hel', 'lo', '▁', 'world'
                # Emit 'world' near the tail to verify clamping to chunk sample length.
                tail_frame = max(len(audio) // 1280, 3)
                emissions = [(99, 1), (10, 2), (11, 3), (12, 4), (13, tail_frame + 2)]
                return " hello world", emissions
            finally:
                self.active -= 1

    engine = NpuEngine.__new__(NpuEngine)
    engine._lock = Lock()
    engine._frame_samples = 1280
    engine._max_samples = SAMPLE_RATE * 600
    engine._space = "▁"
    engine._special_ids = {99}
    engine._language = "auto"
    engine._processor = FakeProcessor({10: "▁hel", 11: "lo", 12: "▁", 13: "world"})
    engine._runtime = FakeRuntime()

    # 600 s silence (skipped) + 600 s speech + 2 s speech = 1202 s total.
    chunk0 = bytes(SAMPLE_RATE * 600 * 2)
    chunk1 = b"\x01\x00" * (SAMPLE_RATE * 600)
    chunk2 = b"\x02\x00" * (SAMPLE_RATE * 2)
    transcript = engine.transcribe(chunk0 + chunk1 + chunk2)

    assert transcript.duration == 1202.0
    assert transcript.text == "hello world hello world"
    assert engine._runtime.calls == [(SAMPLE_RATE * 600, "auto"), (SAMPLE_RATE * 2, "auto")]
    assert transcript.words == [
        Word("hello", 600.0 + (2 * 1280) / SAMPLE_RATE, 600.0 + (4 * 1280) / SAMPLE_RATE, 0.0),
        Word("world", 1200.0, 1200.0, 0.0),
        Word("hello", 1200.0 + (2 * 1280) / SAMPLE_RATE, 1200.0 + (4 * 1280) / SAMPLE_RATE, 0.0),
        Word("world", 1202.0, 1202.0, 0.0),
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(engine.transcribe, [chunk2] * 4))
    assert len(results) == 4
    assert engine._runtime.max_active == 1


def test_word_times_clamps_adjacent_same_frame_overlaps():
    class FakeTokenizer:
        def __init__(self, tokens):
            self._tokens = tokens

        def id_to_token(self, token_id):
            return self._tokens.get(token_id)

    class FakeProcessor:
        def __init__(self, tokens):
            self.tokenizer = FakeTokenizer(tokens)
            self.prompts = {"auto": 101, "fr": 8, "en": 0}

    engine = NpuEngine.__new__(NpuEngine)
    engine._lock = Lock()
    engine._frame_samples = 1280
    engine._max_samples = SAMPLE_RATE * 600
    engine._space = "▁"
    engine._special_ids = {99}
    engine._language = "auto"
    engine._processor = FakeProcessor({10: "▁one", 11: "▁two", 12: "▁th", 13: "ree"})

    # All three words touch frame 5; 'three' finishes on frame 6.
    emissions = [(10, 5), (11, 5), (12, 5), (13, 6)]
    words = engine._word_times("one two three", emissions, 0, SAMPLE_RATE)
    assert words == [
        Word("one", 0.40, 0.40, 0.0),
        Word("two", 0.40, 0.40, 0.0),
        Word("three", 0.40, 0.56, 0.0),
    ]
    for prev, curr in zip(words, words[1:]):
        assert prev.start <= prev.end <= curr.start


def test_npu_language_normalization_rejects_unknown():
    class FakeProcessor:
        prompts = {"auto": 101, "fr": 8, "en": 0, "en-GB": 1}

    engine = NpuEngine.__new__(NpuEngine)
    engine._language = "auto"
    engine._processor = FakeProcessor()
    assert engine._normalize_language("fr") == "fr"
    assert engine._normalize_language("en-AU") == "en"
    assert engine._normalize_language("multi") == "auto"
    with pytest.raises(ValueError, match="Unsupported language"):
        engine._normalize_language("tl")


@pytest.fixture(scope="module")
def real_npu_engine():
    if not _npu_available():
        pytest.skip("Intel NPU or installed Handy Nemotron model is unavailable")
    return load_engine("npu")


def test_npu_loads_all_five_graphs_on_npu(real_npu_engine):
    runtime = real_npu_engine._runtime
    graphs = [
        runtime.encoder,
        runtime.predictor,
        runtime.joint,
        *runtime.subsamplers,
    ]
    assert len(graphs) == 5
    for graph in graphs:
        devices = graph.get_property("EXECUTION_DEVICES")
        devices = [devices] if isinstance(devices, str) else list(devices)
        assert devices and all(str(dev).startswith("NPU") for dev in devices)
    assert real_npu_engine._frame_samples == 1280
    assert real_npu_engine._max_samples == SAMPLE_RATE * 600


def test_npu_empty_silence_and_concurrent_calls(real_npu_engine):
    assert real_npu_engine.transcribe(b"") == Transcript("", [], 0.0)
    assert real_npu_engine.transcribe(bytes(SAMPLE_RATE * 2)) == Transcript("", [], 1.0)

    wav_path = FIXTURE_DIR / "english-smoke.wav"
    if not wav_path.is_file():
        pytest.skip(f"Fixture not present: {wav_path}")
    with wave.open(str(wav_path)) as wav:
        pcm = wav.readframes(wav.getnframes())

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(real_npu_engine.transcribe, [pcm, pcm, pcm]))

    assert all(result.text for result in results)
    assert results[0] == results[1] == results[2]
    for prev, curr in zip(results[0].words, results[0].words[1:]):
        assert 0.0 <= prev.start <= prev.end <= curr.start
    if results[0].words:
        assert results[0].words[-1].end <= results[0].duration


def test_npu_over_600s_offsets_are_sample_accurate(real_npu_engine):
    wav_path = FIXTURE_DIR / "english-timing.wav"
    if not wav_path.is_file():
        pytest.skip(f"Fixture not present: {wav_path}")
    with wave.open(str(wav_path)) as wav:
        speech = wav.readframes(wav.getnframes())

    base = real_npu_engine.transcribe(speech)
    silence_600s = bytes(SAMPLE_RATE * 600 * 2)
    offset_transcript = real_npu_engine.transcribe(silence_600s + speech)

    assert offset_transcript.duration == pytest.approx(600.0 + base.duration)
    assert offset_transcript.text == base.text
    assert len(offset_transcript.words) == len(base.words)
    for shifted, orig in zip(offset_transcript.words, base.words):
        assert shifted.word == orig.word
        assert shifted.start == pytest.approx(600.0 + orig.start)
        assert shifted.end == pytest.approx(600.0 + orig.end)


@pytest.mark.parametrize(
    ("fixture_name", "language", "chunk_bytes"),
    [
        ("english-smoke.wav", "en", 666),
        ("english-timing.wav", "en", 2002),
        ("french-timing.wav", "fr", 3200),
    ],
)
def test_npu_session_matches_batch_and_has_no_overlaps(
    real_npu_engine, fixture_name, language, chunk_bytes
):
    wav_path = FIXTURE_DIR / fixture_name
    if not wav_path.is_file():
        pytest.skip(f"Fixture not present: {wav_path}")
    with wave.open(str(wav_path)) as wav:
        pcm = wav.readframes(wav.getnframes())

    batch = real_npu_engine.transcribe(pcm, language=language)
    session = real_npu_engine.open_session(language=language)
    words: list[Word] = []
    for off in range(0, len(pcm), chunk_bytes):
        words.extend(session.feed(pcm[off : off + chunk_bytes]))
    words.extend(session.flush())

    assert words == batch.words
    for prev, curr in zip(words, words[1:]):
        assert prev.start <= prev.end <= curr.start
    if words:
        assert words[-1].end <= batch.duration


def test_npu_long_silence_reset_keeps_speech_clean_in_batch_and_session(real_npu_engine):
    en_path = FIXTURE_DIR / "english-timing.wav"
    fr_path = FIXTURE_DIR / "french-timing.wav"
    if not en_path.is_file() or not fr_path.is_file():
        pytest.skip("Timing fixtures not present")
    with wave.open(str(en_path)) as w:
        en_pcm = w.readframes(w.getnframes())
    with wave.open(str(fr_path)) as w:
        fr_pcm = w.readframes(w.getnframes())

    lead_sil = bytes(SAMPLE_RATE * 3 * 2)
    mid_sil = bytes(SAMPLE_RATE * 3 * 2)
    combined = lead_sil + en_pcm + mid_sil + fr_pcm

    batch = real_npu_engine.transcribe(combined, language="auto")
    session = real_npu_engine.open_session(language="auto")
    sess_words: list[Word] = []
    for off in range(0, len(combined), 16000):
        sess_words.extend(session.feed(combined[off : off + 16000]))
    sess_words.extend(session.flush())

    assert sess_words == batch.words
    assert len(batch.words) >= 35
    for prev, curr in zip(batch.words, batch.words[1:]):
        assert prev.start <= prev.end <= curr.start
