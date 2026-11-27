"""Anarlog's Deepgram-compatible prerecorded endpoint."""

from __future__ import annotations

from typing import Annotated, TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from .asr import accepts_language_kwarg, resolve_request_language
from .audio import DecoderUnavailable, InvalidAudio, PcmAudio, SAMPLE_RATE, decode_audio
from .deepgram_schema import batch_response, batch_word
from .vocab import VocabularyCorrector

if TYPE_CHECKING:
    from .asr import AsrEngine


CHUNK_FRAMES = 600 * SAMPLE_RATE
router = APIRouter()


def _transcribe(
    engine: AsrEngine,
    audio: PcmAudio,
    diarize: bool,
    punctuate: bool,
    language: str,
    corrector: VocabularyCorrector,
) -> dict:
    pass_language = accepts_language_kwarg(engine.transcribe)
    alternatives = []
    for channel in range(audio.channels):
        texts = []
        words = []
        for start in range(0, audio.frames, CHUNK_FRAMES):
            chunk = audio.mono_chunk(channel, start, start + CHUNK_FRAMES)
            if pass_language:
                transcript = engine.transcribe(chunk, sample_rate=SAMPLE_RATE, language=language)
            else:
                transcript = engine.transcribe(chunk, sample_rate=SAMPLE_RATE)
            corrected = corrector.correct_words(transcript.words)
            text = transcript.text.strip()
            if corrected != transcript.words:
                text = " ".join(word.word for word in corrected)
            if text:
                texts.append(text)
            offset = start / SAMPLE_RATE
            words.extend(batch_word(word, offset, channel, diarize, punctuate) for word in corrected)

        alternatives.append({
            "transcript": " ".join(texts),
            "confidence": sum(word["confidence"] for word in words) / len(words) if words else 0.0,
            "words": words,
        })
    return batch_response(alternatives, audio.frames / SAMPLE_RATE)


@router.post("/v1/listen")
async def listen(
    request: Request,
    channels: Annotated[int, Query(ge=1, le=32)] = 1,
    sample_rate: Annotated[int, Query(ge=1, le=384_000)] = SAMPLE_RATE,
    encoding: str | None = None,
    multichannel: bool = False,
    diarize: bool = False,
    punctuate: bool = False,
    language: Annotated[list[str] | None, Query()] = None,
    languages: Annotated[list[str] | None, Query()] = None,
    detect_language: Annotated[list[str] | None, Query()] = None,
) -> dict:
    body = await request.body()
    try:
        audio = await run_in_threadpool(
            decode_audio,
            body,
            content_type=request.headers.get("content-type", ""),
            encoding=encoding,
            channels=channels,
            sample_rate=sample_rate,
            multichannel=multichannel,
        )
    except InvalidAudio as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except DecoderUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    engine = request.app.state.engine
    resolved_language = resolve_request_language(
        [*(language or []), *(languages or [])],
        detect_language or (),
        supported=getattr(engine, "supported_languages", None),
    )
    return await run_in_threadpool(
        _transcribe, engine, audio, diarize, punctuate, resolved_language,
        VocabularyCorrector.from_query(request.query_params),
    )
