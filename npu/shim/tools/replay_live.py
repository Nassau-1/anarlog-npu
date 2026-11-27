"""Replay a WAV file in real time to a running shim /v1/listen WebSocket endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from urllib.parse import urlencode, urlparse, urlunparse
import wave

import websockets

_FIXTURES = os.environ.get("ANARLOG_NPU_FIXTURES")
DEFAULT_WAV = Path(_FIXTURES) / "english-timing.wav" if _FIXTURES else None


def build_ws_url(
    base_url: str,
    *,
    channels: int,
    sample_rate: int,
    model: str,
    language: str | None,
    slice_seconds: float | None,
) -> str:
    parsed = urlparse(base_url)
    scheme = parsed.scheme or "ws"
    if scheme == "http":
        scheme = "ws"
    elif scheme == "https":
        scheme = "wss"

    path = parsed.path.rstrip("/")
    if not path.endswith("/listen"):
        path = f"{path}/listen" if path else "/v1/listen"

    params: list[tuple[str, str]] = [
        ("encoding", "linear16"),
        ("sample_rate", str(sample_rate)),
        ("channels", str(channels)),
        ("multichannel", "true" if channels > 1 else "false"),
        ("interim_results", "true"),
        ("model", model),
        ("diarize", "true"),
        ("punctuate", "true"),
    ]
    if language:
        params.append(("language", language))
    if slice_seconds is not None:
        params.append(("slice_seconds", str(slice_seconds)))

    query = urlencode(params)
    if parsed.query:
        query = f"{parsed.query}&{query}"
    return urlunparse((scheme, parsed.netloc, path, "", query, ""))


def _print_message(msg: dict, wall_elapsed: float) -> None:
    msg_type = msg.get("type")
    if msg_type == "Results":
        ch_idx = msg.get("channel_index", [0, 1])[0]
        alt = (msg.get("channel") or {}).get("alternatives", [{}])[0]
        transcript = alt.get("transcript", "")
        words = alt.get("words") or []
        slice_start = float(msg.get("start", 0.0))
        slice_dur = float(msg.get("duration", 0.0))
        slice_end = slice_start + slice_dur
        first_word_start = float(words[0]["start"]) if words else slice_start
        caption_delay_wall = wall_elapsed - first_word_start
        print(
            f"[wall={wall_elapsed:6.2f}s | audio={slice_start:6.2f}s..{slice_end:6.2f}s | "
            f"word_start={first_word_start:6.2f}s | caption_delay={caption_delay_wall:6.2f}s] "
            f"ch={ch_idx} is_final={msg.get('is_final')} from_finalize={msg.get('from_finalize')} "
            f"text={transcript!r}"
        )
        for word in words:
            w_start = float(word["start"])
            w_end = float(word["end"])
            w_delay = wall_elapsed - w_start
            print(
                f"    word={word['word']!r:<16} audio_start={w_start:6.3f}s "
                f"audio_end={w_end:6.3f}s wall_rx={wall_elapsed:6.3f}s "
                f"caption_delay={w_delay:6.3f}s"
            )
    elif msg_type == "Metadata":
        print(
            f"[wall={wall_elapsed:6.2f}s] Metadata duration={msg.get('duration')}s "
            f"channels={msg.get('channels')} request_id={msg.get('request_id')}"
        )
    elif msg_type == "Error":
        print(
            f"[wall={wall_elapsed:6.2f}s] Error code={msg.get('error_code')} "
            f"message={msg.get('error_message')!r}"
        )
    else:
        print(f"[wall={wall_elapsed:6.2f}s] {json.dumps(msg)}")


async def replay_wav(
    wav_path: Path,
    *,
    base_url: str,
    chunk_ms: int,
    speed: float,
    model: str,
    language: str | None,
    slice_seconds: float | None,
    finalize_first: bool,
) -> None:
    with wave.open(str(wav_path), "rb") as wav:
        channels = wav.getnchannels()
        sampwidth = wav.getsampwidth()
        sample_rate = wav.getframerate()
        total_frames = wav.getnframes()
        pcm = wav.readframes(total_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}")

    ws_url = build_ws_url(
        base_url,
        channels=channels,
        sample_rate=sample_rate,
        model=model,
        language=language,
        slice_seconds=slice_seconds,
    )
    frame_bytes = channels * sampwidth
    chunk_frames = max(1, int(round(sample_rate * chunk_ms / 1000.0)))
    chunk_bytes = chunk_frames * frame_bytes
    total_duration = total_frames / sample_rate

    print(
        f"Streaming {wav_path} ({channels}ch, {sample_rate} Hz, {total_duration:.2f}s) -> {ws_url} "
        f"(speed={speed}x, chunk={chunk_ms}ms)"
    )

    async with websockets.connect(ws_url) as ws:
        start_wall = time.monotonic()

        async def receiver() -> None:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                wall_elapsed = time.monotonic() - start_wall
                _print_message(json.loads(raw), wall_elapsed)

        recv_task = asyncio.create_task(receiver())
        try:
            sent_frames = 0
            for offset in range(0, len(pcm), chunk_bytes):
                chunk = pcm[offset : offset + chunk_bytes]
                await ws.send(chunk)
                sent_frames += len(chunk) // frame_bytes
                target_wall = start_wall + (sent_frames / sample_rate) / speed
                sleep_for = target_wall - time.monotonic()
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)

            if finalize_first:
                await ws.send(json.dumps({"type": "Finalize"}))
                await asyncio.sleep(0.05)

            await ws.send(json.dumps({"type": "CloseStream"}))
            await recv_task
        finally:
            if not recv_task.done():
                recv_task.cancel()
                await asyncio.gather(recv_task, return_exceptions=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="?", type=Path, default=DEFAULT_WAV, help="Path to PCM16 WAV file")
    parser.add_argument("--url", default="ws://127.0.0.1:8765/v1/listen", help="Shim base or WS URL")
    parser.add_argument("--chunk-ms", type=int, default=100, help="Frame chunk duration in ms")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (1.0 = real time)")
    parser.add_argument("--model", default="nova-3", help="Model query parameter")
    parser.add_argument("--language", default=None, help="Optional language query parameter")
    parser.add_argument("--slice-seconds", type=float, default=None, help="Optional slice_seconds override")
    parser.add_argument("--finalize-first", action="store_true", help="Send Finalize before CloseStream")
    args = parser.parse_args()
    if args.wav is None:
        parser.error("pass a WAV path or set ANARLOG_NPU_FIXTURES")

    asyncio.run(
        replay_wav(
            args.wav,
            base_url=args.url,
            chunk_ms=args.chunk_ms,
            speed=args.speed,
            model=args.model,
            language=args.language,
            slice_seconds=args.slice_seconds,
            finalize_first=args.finalize_first,
        )
    )


if __name__ == "__main__":
    main()
