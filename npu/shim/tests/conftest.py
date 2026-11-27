from dataclasses import dataclass
from importlib import import_module
import struct
import sys
from types import ModuleType

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def batch_client(monkeypatch):
    try:
        asr = import_module("anarlog_npu_shim.asr")
    except ModuleNotFoundError as error:
        if error.name != "anarlog_npu_shim.asr":
            raise

        @dataclass(frozen=True)
        class Word:
            word: str
            start: float
            end: float
            confidence: float

        @dataclass(frozen=True)
        class Transcript:
            text: str
            words: list[Word]
            duration: float

        asr = ModuleType("anarlog_npu_shim.asr")
        asr.Word = Word
        asr.Transcript = Transcript
        asr.SAMPLE_RATE = 16_000
        monkeypatch.setitem(sys.modules, asr.__name__, asr)

    class SampleReadingEngine:
        def transcribe(self, pcm16_mono: bytes, sample_rate: int = 16_000):
            assert sample_rate == 16_000
            frame_count = len(pcm16_mono) // 2
            assert 0 < frame_count <= 600 * sample_rate
            label = str(struct.unpack_from("<h", pcm16_mono)[0])
            word = asr.Word(label, 1 / sample_rate, 2 / sample_rate, 0.75)
            return asr.Transcript(label, [word], frame_count / sample_rate)

    def load_engine(kind):
        assert kind == "fake"
        return SampleReadingEngine()

    monkeypatch.setenv("ANARLOG_NPU_ENGINE", "fake")
    monkeypatch.setattr(asr, "load_engine", load_engine, raising=False)
    from anarlog_npu_shim.app import app

    with TestClient(app) as client:
        yield client
