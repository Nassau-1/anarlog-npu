from urllib.parse import urlencode

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from starlette.datastructures import QueryParams

from anarlog_npu_shim.asr import Transcript, Word
from anarlog_npu_shim.batch import router as batch_router
from anarlog_npu_shim.live import router as live_router
from anarlog_npu_shim.vocab import VocabularyCorrector


def timed(text):
    return [Word(word, index * 0.1, (index + 1) * 0.1, 0.9)
            for index, word in enumerate(text.split())]


def correct(text, *terms, **settings):
    words = VocabularyCorrector(terms, **settings).correct_words(timed(text))
    return " ".join(word.word for word in words)


def test_finance_aliases_are_exact_and_keep_context():
    assert correct("L'ébitda 12,5 %; dcf/ebitda et le b f r.") == "L'EBITDA 12,5 %; DCF/EBITDA et le BFR."
    assert correct("EBITDA's cap ex and free cashflow.") == "EBITDA's CAPEX and free cash flow."
    assert correct("Le besoin en fond de roulement.") == "Le besoin en fonds de roulement."
    unchanged = "123nopat ebitda2026 préebitda ébitdax n, o, p, a, t. Le tri des déchets."
    assert correct(unchanged) == unchanged
    assert correct("Le tri cible est de 15 %.") == "Le TRI cible est de 15 %."


def test_keyterm_spelling_takes_precedence_over_glossary():
    assert correct("Nopa et l'ébitda.", "Nopa", "Ebitda") == "Nopa et l'Ebitda."
    assert correct("free cashflow", "Free Cashflow") == "Free Cashflow"


def test_fuzzy_names_in_french_and_english():
    assert correct("«francoise duran»; Michell.", "Françoise Durand", "Michelle") == "«Françoise Durand»; Michelle."
    assert correct("cote d'ivoire", "Côte d’Ivoire") == "Côte d’Ivoire"
    assert correct("andre\u0301", "André") == "André"
    assert correct("opnai", "OPENAI") == "OPENAI"
    assert correct("Michell.", "Michelle", threshold=0) == "Michell."


def test_fuzzy_protects_common_words_short_terms_numbers_and_punctuation():
    assert correct("night, chat, are", "Knight", "Chad", "Ari") == "night, chat, are"
    assert correct("ac AC; xa X A", "AC", "XA") == "ac AC; xa X A"
    assert correct("Version 2025.", "Version 2026") == "Version 2025."
    assert correct("Charge, Bee", "ChargeBee") == "Charge, Bee"
    assert correct("Michell (elsewhere)", "Michelle") == "Michelle (elsewhere)"


@pytest.mark.parametrize(("text", "terms", "expected"), [
    ("Charge Bee, next", ("ChargeBee",), "ChargeBee,"),
    ("cap ex, next", (), "CAPEX,"),
])
def test_merges_span_with_original_timing(text, terms, expected):
    original = timed(text)
    original[1] = Word(original[1].word, 0.1, 0.2, 0.7)
    corrected = VocabularyCorrector(terms).correct_words(original)
    assert corrected == [Word(expected, 0.0, 0.2, 0.7), original[2]]


def test_config_reads_local_defaults_and_preserves_request_priority(monkeypatch, tmp_path):
    file = tmp_path / "vocab.txt"
    file.write_text("CHARGEBEE\nMichelle\n", encoding="utf-8-sig")
    monkeypatch.setenv("ANARLOG_NPU_VOCAB_FILE", str(file))
    monkeypatch.setenv("ANARLOG_NPU_GLOSSARY", "off")
    monkeypatch.setenv("ANARLOG_NPU_KEYTERM_THRESHOLD", "0")
    corrector = VocabularyCorrector.from_query(QueryParams({"keyterm": "ChargeBee"}))
    words = corrector.correct_words(timed("chargebee michelle Michell ebitda"))
    assert [word.word for word in words] == ["ChargeBee", "Michelle", "Michell", "ebitda"]


class BatchEngine:
    def transcribe(self, pcm, sample_rate):
        return Transcript("charge bee, michelle.", timed("charge bee, michelle."), len(pcm) / 2 / sample_rate)


class StreamingEngine(BatchEngine):
    def open_session(self, language, sample_rate):
        class Session:
            def feed(self, pcm):
                return timed("charge bee, michelle.")

            def flush(self):
                return []

        return Session()


@pytest.mark.parametrize("parameter", ["keyterm", "keywords"])
@pytest.mark.parametrize("transport", ["batch", "live stateless", "live stateful"])
def test_routes_correct_repeated_query_terms(parameter, transport):
    app = FastAPI()
    app.include_router(batch_router)
    app.include_router(live_router)
    app.state.engine = StreamingEngine() if transport == "live stateful" else BatchEngine()
    app.state.slice_seconds = 0.5
    first = "ChargeBee:2.5" if parameter == "keywords" else "ChargeBee"
    query = urlencode([
        ("encoding", "linear16"), ("punctuate", "true"),
        (parameter, first), (parameter, "Michelle"),
    ])
    path = "/v1/listen?" + query
    pcm = b"\x01\x00" * 8000
    with TestClient(app) as client:
        if transport == "batch":
            response = client.post(path, content=pcm)
            assert response.status_code == 200
            alternative = response.json()["results"]["channels"][0]["alternatives"][0]
        else:
            with client.websocket_connect(path) as ws:
                ws.send_bytes(pcm)
                ws.send_text('{"type":"CloseStream"}')
                message = ws.receive_json()
                assert message["type"] == "Results"
                alternative = message["channel"]["alternatives"][0]
    assert alternative["transcript"] == "ChargeBee, Michelle."
    assert [word["punctuated_word"] for word in alternative["words"]] == ["ChargeBee,", "Michelle."]
    assert alternative["words"][0]["start"] == 0.0
    assert alternative["words"][0]["end"] == 0.2
