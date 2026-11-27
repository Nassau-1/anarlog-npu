"""Thread-safe speech recognition contract for the local shim."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import inspect
import os
from threading import Lock
from typing import Protocol

SAMPLE_RATE = 16000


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


class AsrSession(Protocol):
    def feed(self, pcm16_mono: bytes) -> list[Word]:
        """Feed aligned 16 kHz mono PCM16 audio and return newly finalized words."""
        ...

    def flush(self) -> list[Word]:
        """Flush buffered tail audio and return remaining finalized words."""
        ...


class AsrEngine(Protocol):
    def transcribe(
        self, pcm16_mono: bytes, sample_rate: int = SAMPLE_RATE, *, language: str = "auto"
    ) -> Transcript:
        """Block until transcription completes, with times relative to the input."""
        ...

    def open_session(self, language: str = "auto", sample_rate: int = SAMPLE_RATE) -> AsrSession:
        """Open a stateful streaming transcription session for one mono channel."""
        ...


def resolve_prompt_language(
    language: str, supported: Mapping[str, object] | Iterable[str]
) -> str | None:
    """Resolve a single BCP-47-ish language tag against a supported prompt set, or None."""
    keys = list(supported.keys()) if isinstance(supported, Mapping) else list(supported)
    if not keys:
        return None
    norm = language.strip().replace("_", "-")
    if not norm:
        return None
    lowered_map = {key.lower(): key for key in keys}
    low = norm.lower()
    if low in ("multi", "auto"):
        return lowered_map.get("auto")
    if low in lowered_map:
        return lowered_map[low]

    base = low.split("-", 1)[0]
    if base in lowered_map:
        return lowered_map[base]

    # Prompts such as ja-JP, zh-CN, vi-VN only appear with a region suffix.
    doubled = f"{base}-{base}"
    if doubled in lowered_map:
        return lowered_map[doubled]
    prefix_matches = sorted(key for key in keys if key.lower().startswith(f"{base}-"))
    if not prefix_matches:
        return None
    if isinstance(supported, Mapping):
        for preferred in (f"{base}-cn", f"{base}-jp", f"{base}-vn"):
            if preferred in lowered_map:
                return lowered_map[preferred]
    return prefix_matches[0]


def resolve_request_language(
    languages: Sequence[str] = (),
    detect_languages: Sequence[str] = (),
    supported: Mapping[str, object] | Iterable[str] | None = None,
) -> str:
    """Map Deepgram/anarlog query language parameters to a single runtime language or 'auto'.

    Policy via ANARLOG_NPU_LANGUAGE:
      - "auto" (default): ignore the client hint. anarlog sends its UI "spoken language"
        (e.g. en-GB) even for bilingual meetings, and forcing it makes Nemotron turn French
        speech into English. The model detects and switches languages on its own.
      - "client": honour anarlog's language parameters (single language passes through,
        "multi" or several languages become "auto").
      - any language code (e.g. "fr"): always use that language.
    """
    policy = os.environ.get("ANARLOG_NPU_LANGUAGE", "auto").strip() or "auto"
    if policy.lower() == "auto":
        return "auto"
    if policy.lower() != "client":
        if supported is not None:
            resolved = resolve_prompt_language(policy, supported)
            return resolved or "auto"
        return policy
    tokens: list[str] = []
    for raw in languages:
        for part in raw.split(","):
            if cleaned := part.strip():
                tokens.append(cleaned)

    detect_tokens = [
        part.strip()
        for raw in detect_languages
        for part in raw.split(",")
        if part.strip()
    ]
    if any(tok.lower() in ("multi", "auto") for tok in tokens):
        return "auto"
    if any(tok.lower() not in ("false", "0", "no", "off") for tok in detect_tokens) and not tokens:
        return "auto"

    unique: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        key = tok.lower().replace("_", "-")
        if key not in seen:
            seen.add(key)
            unique.append(tok)

    if len(unique) != 1:
        return "auto"

    single = unique[0]
    if supported is None:
        return single
    resolved = resolve_prompt_language(single, supported)
    return resolved if resolved is not None else "auto"


def accepts_language_kwarg(fn) -> bool:
    """Return True if a callable accepts a 'language' keyword argument."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "language" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _sample_count(pcm16_mono: bytes, sample_rate: int) -> int:
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"ASR requires {SAMPLE_RATE} Hz PCM16 mono")
    if len(pcm16_mono) % 2:
        raise ValueError("PCM16 ends with an incomplete sample")
    return len(pcm16_mono) // 2


class FakeSession:
    """Stateful streaming session matching FakeEngine block semantics."""

    def __init__(self, engine: "FakeEngine", language: str = "auto") -> None:
        self._engine = engine
        self.language = language
        self._buffer = bytearray()
        self._sample_offset = 0
        self._word_index = 0

    def feed(self, pcm16_mono: bytes) -> list[Word]:
        _sample_count(pcm16_mono, SAMPLE_RATE)
        if not pcm16_mono:
            return []
        block_samples = SAMPLE_RATE // 2
        block_bytes = block_samples * 2
        with self._engine._lock:
            self._buffer.extend(pcm16_mono)
            words: list[Word] = []
            offset = 0
            while offset + block_bytes <= len(self._buffer):
                block = bytes(self._buffer[offset : offset + block_bytes])
                start = self._sample_offset
                end = start + block_samples
                if block.count(0) != len(block):
                    words.append(
                        Word(f"w{self._word_index}", start / SAMPLE_RATE, end / SAMPLE_RATE, 1.0)
                    )
                    self._word_index += 1
                self._sample_offset = end
                offset += block_bytes
            if offset:
                del self._buffer[:offset]
            return words

    def flush(self) -> list[Word]:
        with self._engine._lock:
            if not self._buffer:
                return []
            samples = len(self._buffer) // 2
            block = bytes(self._buffer)
            self._buffer.clear()
            start = self._sample_offset
            end = start + samples
            self._sample_offset = end
            if block.count(0) != len(block):
                word = Word(f"w{self._word_index}", start / SAMPLE_RATE, end / SAMPLE_RATE, 1.0)
                self._word_index += 1
                return [word]
            return []


class FakeEngine:
    """Emit one deterministic word per nonzero half-second audio block."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.last_language: str | None = None

    def transcribe(
        self, pcm16_mono: bytes, sample_rate: int = SAMPLE_RATE, *, language: str = "auto"
    ) -> Transcript:
        samples = _sample_count(pcm16_mono, sample_rate)
        block_samples = sample_rate // 2
        with self._lock:
            self.last_language = language
            words = []
            for start in range(0, samples, block_samples):
                end = min(samples, start + block_samples)
                block = pcm16_mono[2 * start : 2 * end]
                if block.count(0) != len(block):
                    words.append(Word(f"w{len(words)}", start / sample_rate, end / sample_rate, 1.0))
            return Transcript(" ".join(word.word for word in words), words, samples / sample_rate)

    def open_session(self, language: str = "auto", sample_rate: int = SAMPLE_RATE) -> FakeSession:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"ASR requires {SAMPLE_RATE} Hz PCM16 mono")
        with self._lock:
            self.last_language = language
        return FakeSession(self, language=language)


def load_engine(kind: str = "npu", **kw) -> AsrEngine:
    if kind == "npu":
        from .npu_engine import NpuEngine

        return NpuEngine(**kw)
    if kind == "fake":
        return FakeEngine(**kw)
    raise ValueError(f"Unknown ASR engine {kind!r}. Expected 'npu' or 'fake'.")
