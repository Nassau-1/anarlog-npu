from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import pytest

from anarlog_npu_shim.asr import (
    SAMPLE_RATE,
    AsrEngine,
    Transcript,
    Word,
    load_engine,
    resolve_prompt_language,
    resolve_request_language,
)


def test_fake_transcribes_nonzero_blocks_using_buffer_relative_times():
    voiced = b"\x00\x80" * (SAMPLE_RATE // 2)
    silence = bytes(SAMPLE_RATE)
    engine: AsrEngine = load_engine("fake")

    assert engine.transcribe(silence + voiced + silence + voiced[:4]) == Transcript(
        "w0 w1",
        [Word("w0", 0.5, 1.0, 1.0), Word("w1", 1.5, 1.5 + 2 / SAMPLE_RATE, 1.0)],
        1.5 + 2 / SAMPLE_RATE,
    )


def test_fake_session_matches_transcribe_across_arbitrary_feeds_and_resets_after_flush():
    voiced = b"\x00\x80" * (SAMPLE_RATE // 2)
    silence = bytes(SAMPLE_RATE)
    pcm = silence + voiced + silence + voiced[:4]
    engine = load_engine("fake")

    expected = engine.transcribe(pcm, language="fr")
    assert engine.last_language == "fr"

    session = engine.open_session(language="fr")
    assert session.language == "fr"
    actual_words: list[Word] = []
    offset = 0
    step = 666
    while offset < len(pcm):
        actual_words.extend(session.feed(pcm[offset : offset + step]))
        offset += step
        step = 2002 if step == 666 else 666
    actual_words.extend(session.flush())
    assert actual_words == expected.words

    # Feeding more audio after flush keeps absolute timestamps advancing.
    more = session.feed(voiced)
    more.extend(session.flush())
    start_s = (len(pcm) // 2) / SAMPLE_RATE
    end_s = (len(pcm) // 2 + SAMPLE_RATE // 2) / SAMPLE_RATE
    assert more == [Word("w2", start_s, end_s, 1.0)]


def test_fake_silence_empty_and_concurrent_calls_do_not_share_state():
    engine = load_engine("fake")
    voiced = b"\x01\x00" * (SAMPLE_RATE // 2)
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(engine.transcribe, [voiced, b"", bytes(SAMPLE_RATE), voiced]))

    word = Word("w0", 0.0, 0.5, 1.0)
    assert results == [Transcript("w0", [word], 0.5), Transcript("", [], 0.0),
                       Transcript("", [], 0.5), Transcript("w0", [word], 0.5)]
    assert results[0].words is not results[-1].words
    with pytest.raises(FrozenInstanceError):
        results[0].duration = 0.0


def test_engine_rejects_invalid_audio_and_unknown_backend():
    engine = load_engine("fake")
    with pytest.raises(ValueError, match="16000"):
        engine.transcribe(b"", sample_rate=8000)
    with pytest.raises(ValueError, match="16000"):
        engine.open_session(sample_rate=8000)
    with pytest.raises(ValueError, match="incomplete"):
        engine.transcribe(b"\x00")
    session = engine.open_session()
    with pytest.raises(ValueError, match="incomplete"):
        session.feed(b"\x00")
    with pytest.raises(ValueError, match="Unknown ASR engine"):
        load_engine("cpu")


def test_language_policy_defaults_to_auto_and_supports_fixed(monkeypatch):
    prompts = {"auto": 0, "en": 1, "fr": 2}
    monkeypatch.delenv("ANARLOG_NPU_LANGUAGE", raising=False)
    # anarlog sends its UI language (e.g. en-GB) even for bilingual meetings.
    assert resolve_request_language(["en-GB"], [], prompts) == "auto"
    monkeypatch.setenv("ANARLOG_NPU_LANGUAGE", "fr")
    assert resolve_request_language(["en-GB"], [], prompts) == "fr"
    monkeypatch.setenv("ANARLOG_NPU_LANGUAGE", "xx")
    assert resolve_request_language(["en-GB"], [], prompts) == "auto"


def test_language_resolution_maps_single_multi_and_region_tags(monkeypatch):
    monkeypatch.setenv("ANARLOG_NPU_LANGUAGE", "client")
    prompts = {
        "auto": 101,
        "en": 0,
        "en-US": 0,
        "en-GB": 1,
        "fr": 8,
        "fr-CA": 100,
        "ja-JA": 10,
        "ja-JP": 10,
        "zh-CN": 4,
        "zh-ZH": 4,
    }
    assert resolve_prompt_language("fr", prompts) == "fr"
    assert resolve_prompt_language("FR", prompts) == "fr"
    assert resolve_prompt_language("fr_ca", prompts) == "fr-CA"
    assert resolve_prompt_language("en-AU", prompts) == "en"
    assert resolve_prompt_language("ja", prompts) == "ja-JA"
    assert resolve_prompt_language("multi", prompts) == "auto"
    assert resolve_prompt_language("tl", prompts) is None

    assert resolve_request_language([], [], prompts) == "auto"
    assert resolve_request_language(["fr"], [], prompts) == "fr"
    assert resolve_request_language(["fr", "fr-FR"], [], prompts) == "auto"
    assert resolve_request_language(["en", "fr"], [], prompts) == "auto"
    assert resolve_request_language(["multi"], [], prompts) == "auto"
    assert resolve_request_language(["en", "multi"], [], prompts) == "auto"
    assert resolve_request_language(["fr,en"], [], prompts) == "auto"
    assert resolve_request_language(["tl"], [], prompts) == "auto"
    assert resolve_request_language([], ["true"], prompts) == "auto"
    assert resolve_request_language([], ["en", "fr"], prompts) == "auto"
