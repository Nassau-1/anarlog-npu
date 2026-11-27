from io import BytesIO
import struct
from uuid import UUID
import wave

import pytest


def wav_bytes(pcm, channels=1, sample_rate=16_000):
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((channels, 2, sample_rate, 0, "NONE", ""))
        wav.writeframes(pcm)
    return output.getvalue()


def test_mono_matches_deepgram_batch_deserializer(batch_client):
    response = batch_client.post(
        "/v1/listen?model=nemotron&language=fr&diarize=true&multichannel=false"
        "&punctuate=true&smart_format=true&utterances=true&numerals=true"
        "&filler_words=false&dictation=false&paragraphs=false&profanity_filter=false"
        "&measurements=false&topics=false&sentiment=false&intents=false"
        "&detect_entities=false&mip_opt_out=true",
        headers={
            "Authorization": "Token local-placeholder",
            "Accept": "application/json",
            "Content-Type": "audio/wav",
        },
        content=wav_bytes(struct.pack("<h", 42) * 16_000),
    )
    assert response.status_code == 200
    payload = response.json()

    # Compare with DeepgramBatchResponse through DeepgramBatchWord in
    # crates/owhisper-client/src/adapter/deepgram/batch.rs:83-116.
    assert set(payload) == {"metadata", "results"}
    metadata = payload["metadata"]  # serde_json::Value on the wire
    assert UUID(metadata["request_id"]).version == 4
    assert metadata["channels"] == 1
    assert metadata["duration"] == 1.0
    assert payload["results"] == {
        "channels": [{"alternatives": [{
            "transcript": "42",
            "confidence": 0.75,
            "words": [{
                "word": "42",
                "start": 1 / 16_000,
                "end": 2 / 16_000,
                "confidence": 0.75,
                "speaker": 0,
                "punctuated_word": "42",
            }],
        }]}],
    }


def test_stereo_file_preserves_channel_order_without_raw_query_params(batch_client):
    response = batch_client.post(
        "/v1/listen?multichannel=true&diarize=true&detect_language=en&detect_language=fr",
        headers={"Content-Type": "audio/wav"},
        content=wav_bytes(struct.pack("<hh", 431, -952) * 16_000, channels=2),
    )
    assert response.status_code == 200
    payload = response.json()
    alternatives = [channel["alternatives"][0] for channel in payload["results"]["channels"]]
    assert payload["metadata"]["channels"] == 2
    assert [alt["transcript"] for alt in alternatives] == ["431", "-952"]
    assert [alt["words"][0]["speaker"] for alt in alternatives] == [0, 1]


def test_batch_offsets_follow_pcm_frames_after_600_seconds(batch_client):
    first = struct.pack("<h", 19) * (600 * 16_000)
    last = struct.pack("<h", -55) * 3
    response = batch_client.post(
        "/v1/listen",
        headers={"Content-Type": "audio/wav"},
        content=wav_bytes(first + last),
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["metadata"]["duration"] == 600 + 3 / 16_000
    alternative = payload["results"]["channels"][0]["alternatives"][0]
    assert alternative["transcript"] == "19 -55"
    assert [word["start"] for word in alternative["words"]] == [1 / 16_000, 600 + 1 / 16_000]
    assert [word["end"] for word in alternative["words"]] == [2 / 16_000, 600 + 2 / 16_000]


def test_raw_linear16_uses_query_channel_count(batch_client):
    response = batch_client.post(
        "/v1/listen?encoding=linear16&sample_rate=16000&channels=2&multichannel=true",
        headers={"Content-Type": "application/octet-stream"},
        content=struct.pack("<hh", -1234, 5678) * 4,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["metadata"]["duration"] == 4 / 16_000
    alternatives = [channel["alternatives"][0] for channel in payload["results"]["channels"]]
    assert [alt["transcript"] for alt in alternatives] == ["-1234", "5678"]
    assert alternatives[0]["words"][0]["speaker"] is None
    assert alternatives[0]["words"][0]["punctuated_word"] is None


@pytest.mark.parametrize("pcm", [b"", b"\x01\x00\x02"])
def test_raw_linear16_rejects_empty_or_incomplete_frames(batch_client, pcm):
    response = batch_client.post(
        "/v1/listen?encoding=linear16&channels=2",
        headers={"Content-Type": "application/octet-stream"},
        content=pcm,
    )
    assert response.status_code == 400


def test_health_is_available_after_startup(batch_client):
    response = batch_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("query", "expected_lang"),
    [
        ("", "auto"),
        ("language=fr", "fr"),
        ("language=multi", "auto"),
        ("language=en&language=fr", "auto"),
        ("detect_language=true", "auto"),
        ("detect_language=en&detect_language=fr", "auto"),
        ("language=en-AU", "en"),
        ("language=tl", "auto"),
    ],
)
def test_batch_forwards_resolved_language(monkeypatch, query, expected_lang):
    monkeypatch.setenv("ANARLOG_NPU_LANGUAGE", "client")
    from anarlog_npu_shim import asr
    from anarlog_npu_shim.app import app
    from fastapi.testclient import TestClient

    class LanguageRecordingEngine:
        supported_languages = {"auto": 101, "en": 0, "fr": 8}

        def __init__(self):
            self.languages = []

        def transcribe(self, pcm16_mono: bytes, sample_rate: int = 16_000, *, language: str = "auto"):
            self.languages.append(language)
            return asr.Transcript("ok", [asr.Word("ok", 0.0, 0.2, 1.0)], len(pcm16_mono) / 2 / sample_rate)

    engine = LanguageRecordingEngine()
    monkeypatch.setenv("ANARLOG_NPU_ENGINE", "fake")
    monkeypatch.setattr(asr, "load_engine", lambda kind: engine)
    with TestClient(app) as client:
        path = f"/v1/listen?{query}" if query else "/v1/listen"
        resp = client.post(
            path,
            headers={"Content-Type": "audio/wav"},
            content=wav_bytes(struct.pack("<h", 10) * 16_000),
        )
    assert resp.status_code == 200
    assert engine.languages == [expected_lang]
