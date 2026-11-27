"""Build a stereo 16 kHz PCM16 simulated meeting WAV and ground-truth sidecar JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import wave

import numpy as np

SAMPLE_RATE = 16_000
SAMPLE_WIDTH = 2


def _load_mono_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getcomptype()) != (
            1,
            SAMPLE_WIDTH,
            SAMPLE_RATE,
            "NONE",
        ):
            raise ValueError(
                f"{path.name} must be mono 16 kHz PCM16 WAV "
                f"(got ch={wf.getnchannels()}, sw={wf.getsampwidth()}, sr={wf.getframerate()})"
            )
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").copy()


def build_meeting(
    recordings_dir: Path,
    out_wav: Path,
    *,
    sidecar_path: Path | None = None,
    min_duration: float = 740.0,
    gap_seconds: float = 0.8,
    overlap_seconds: float = 1.2,
    overlap_every: int = 5,
    seed: int = 42,
) -> dict:
    """Assemble alternating ch0/ch1 turns with occasional overlaps and >= min_duration total."""
    wav_paths = sorted(recordings_dir.glob("*.wav"))
    if len(wav_paths) < 2:
        raise ValueError(f"Need at least 2 WAV files in {recordings_dir}")

    clips = [(p.name, _load_mono_wav(p)) for p in wav_paths]
    rng = random.Random(seed)
    order = list(range(len(clips)))
    rng.shuffle(order)

    # Ensure we also have a couple of medium/short clips ready for the final simultaneous tail.
    short_indices = sorted(range(len(clips)), key=lambda idx: len(clips[idx][1]))
    final_pair = [short_indices[0], short_indices[1]]

    gap_samples = int(round(gap_seconds * SAMPLE_RATE))
    overlap_samples = int(round(overlap_seconds * SAMPLE_RATE))
    min_samples = int(round(min_duration * SAMPLE_RATE))

    turns: list[dict] = []
    cursor_sample = int(0.5 * SAMPLE_RATE)  # 0.5s leading silence
    ch_end = [0, 0]
    channel = 0
    order_pos = 0
    turn_idx = 0

    def next_clip(exclude_names: set[str] | None = None) -> tuple[str, np.ndarray]:
        nonlocal order_pos
        for _ in range(len(order)):
            idx = order[order_pos % len(order)]
            order_pos += 1
            if order_pos % len(order) == 0:
                rng.shuffle(order)
            name, pcm = clips[idx]
            if exclude_names is None or name not in exclude_names:
                return name, pcm
        name, pcm = clips[order[0]]
        return name, pcm

    # Reserve ~25s headroom before min_samples so the final pair lands past min_duration.
    target_before_tail = max(0, min_samples - int(15 * SAMPLE_RATE))
    while cursor_sample < target_before_tail:
        name, pcm = next_clip()
        is_overlap = turn_idx > 0 and overlap_every > 0 and (turn_idx % overlap_every == 0)
        if is_overlap and turns:
            prev = turns[-1]
            desired_start = max(ch_end[channel] + int(0.2 * SAMPLE_RATE), prev["end_sample"] - overlap_samples)
            start_sample = min(desired_start, prev["end_sample"] - int(0.3 * SAMPLE_RATE))
            start_sample = max(start_sample, ch_end[channel] + int(0.1 * SAMPLE_RATE))
        else:
            start_sample = max(cursor_sample, ch_end[channel] + gap_samples)

        end_sample = start_sample + len(pcm)
        turns.append(
            {
                "turn_index": turn_idx,
                "file_name": name,
                "channel": channel,
                "start_sample": int(start_sample),
                "end_sample": int(end_sample),
                "start_seconds": start_sample / SAMPLE_RATE,
                "end_seconds": end_sample / SAMPLE_RATE,
                "duration_seconds": len(pcm) / SAMPLE_RATE,
                "overlaps_previous": bool(turns and start_sample < turns[-1]["end_sample"]),
                "_pcm": pcm,
            }
        )
        ch_end[channel] = end_sample
        cursor_sample = max(ch_end[0], ch_end[1]) + gap_samples
        channel = 1 - channel
        turn_idx += 1

    # Add a final staggered turn on BOTH channels so both channels have buffered speech at Finalize.
    # Place them so they end within ~2-4s of each other and >= min_samples.
    tail_base = max(ch_end[0], ch_end[1]) + gap_samples
    pair_clips = [clips[final_pair[0]], clips[final_pair[1]]]
    longer_len = max(len(pair_clips[0][1]), len(pair_clips[1][1]))
    if tail_base + longer_len < min_samples:
        tail_base = min_samples - longer_len + SAMPLE_RATE

    for ch_idx, (name, pcm) in enumerate(pair_clips):
        # End ch0 ~0.8s earlier than ch1 (or vice versa) while overlapping in time so both sit in the final <20s slice.
        end_target = tail_base + longer_len - (int(0.8 * SAMPLE_RATE) if ch_idx == 0 else 0)
        start_sample = max(ch_end[ch_idx] + gap_samples, end_target - len(pcm))
        end_sample = start_sample + len(pcm)
        turns.append(
            {
                "turn_index": turn_idx,
                "file_name": name,
                "channel": ch_idx,
                "start_sample": int(start_sample),
                "end_sample": int(end_sample),
                "start_seconds": start_sample / SAMPLE_RATE,
                "end_seconds": end_sample / SAMPLE_RATE,
                "duration_seconds": len(pcm) / SAMPLE_RATE,
                "overlaps_previous": bool(turns and start_sample < turns[-1]["end_sample"]),
                "_pcm": pcm,
            }
        )
        ch_end[ch_idx] = end_sample
        turn_idx += 1

    total_samples = max(ch_end[0], ch_end[1]) + int(0.5 * SAMPLE_RATE)
    stereo = np.zeros((total_samples, 2), dtype="<i2")
    for turn in turns:
        pcm = turn.pop("_pcm")
        ch = turn["channel"]
        s = turn["start_sample"]
        e = turn["end_sample"]
        stereo[s:e, ch] = pcm

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(stereo.tobytes())

    sidecar = {
        "sample_rate": SAMPLE_RATE,
        "channels": 2,
        "total_samples": int(total_samples),
        "duration_seconds": total_samples / SAMPLE_RATE,
        "turn_count": len(turns),
        "turns": turns,
    }
    sidecar_target = sidecar_path or out_wav.with_suffix(".json")
    sidecar_target.parent.mkdir(parents=True, exist_ok=True)
    sidecar_target.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return sidecar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings_dir", type=Path, help="Directory of mono 16 kHz PCM16 WAV files")
    parser.add_argument("out_wav", type=Path, help="Output stereo WAV path")
    parser.add_argument("--sidecar", type=Path, default=None, help="Output sidecar JSON path")
    parser.add_argument("--min-duration", type=float, default=740.0, help="Minimum meeting duration in seconds")
    parser.add_argument("--gap-seconds", type=float, default=0.8, help="Gap between non-overlapping turns")
    parser.add_argument("--overlap-seconds", type=float, default=1.2, help="Overlap duration on overlap turns")
    parser.add_argument("--overlap-every", type=int, default=5, help="Insert overlap every N turns (0 disables)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for turn ordering")
    args = parser.parse_args()

    sidecar = build_meeting(
        args.recordings_dir,
        args.out_wav,
        sidecar_path=args.sidecar,
        min_duration=args.min_duration,
        gap_seconds=args.gap_seconds,
        overlap_seconds=args.overlap_seconds,
        overlap_every=args.overlap_every,
        seed=args.seed,
    )
    print(
        f"Wrote {args.out_wav} ({sidecar['duration_seconds']:.2f}s, "
        f"{sidecar['turn_count']} turns) and sidecar {args.sidecar or args.out_wav.with_suffix('.json')}"
    )


if __name__ == "__main__":
    main()
