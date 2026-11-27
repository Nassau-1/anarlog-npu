"""Serialize the prerecorded wire shape consumed by owhisper-client."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from .asr import Word


def batch_word(word: Word, offset: float, channel: int, diarize: bool, punctuate: bool) -> dict:
    return {
        "word": word.word,
        "start": offset + word.start,
        "end": offset + word.end,
        "confidence": word.confidence,
        "speaker": channel if diarize else None,
        "punctuated_word": word.word if punctuate else None,
    }


def batch_response(alternatives: list[dict], duration: float) -> dict:
    return {
        "metadata": {
            "request_id": str(uuid4()),
            "created": datetime.now(timezone.utc).isoformat(),
            "duration": duration,
            "channels": len(alternatives),
        },
        "results": {"channels": [{"alternatives": [alt]} for alt in alternatives]},
    }
