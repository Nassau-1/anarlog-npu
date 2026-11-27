"""Measure word-start error and warm ASR latency on the local WAV/TSV fixtures."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
import unicodedata
import wave

from anarlog_npu_shim.asr import SAMPLE_RATE, load_engine


def normalized(word: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFC", word.casefold()) if char.isalnum())


def align(expected: list[str], actual: list[str]):
    """Return edit-aligned word indices, using None for gaps."""
    rows, cols = len(expected), len(actual)
    cost = [[0] * (cols + 1) for _ in range(rows + 1)]
    cost[0] = list(range(cols + 1))
    for i in range(1, rows + 1):
        cost[i][0] = i
        for j in range(1, cols + 1):
            cost[i][j] = min(
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
                cost[i - 1][j - 1] + (expected[i - 1] != actual[j - 1]),
            )
    pairs = []
    i, j = rows, cols
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (expected[i - 1] != actual[j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return reversed(pairs)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def report_timing(path: Path, words) -> None:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reference = [(float(start_ms), word) for start_ms, word in csv.reader(source, delimiter="\t")]
    expected = [normalized(word) for _, word in reference]
    actual = [normalized(word.word) for word in words]
    errors = []
    print("word\tref_ms\tactual_ms\terror_ms")
    for i, j in align(expected, actual):
        if i is None:
            print(f"INSERT {words[j].word}\t-\t{words[j].start * 1000:.0f}\t-")
        elif j is None:
            print(f"DELETE {reference[i][1]}\t{reference[i][0]:.0f}\t-\t-")
        elif expected[i] != actual[j]:
            print(f"SUBSTITUTE {reference[i][1]} -> {words[j].word}\t"
                  f"{reference[i][0]:.0f}\t{words[j].start * 1000:.0f}\t-")
        else:
            reference_ms, word = reference[i]
            actual_ms = words[j].start * 1000
            error = actual_ms - reference_ms
            errors.append(abs(error))
            print(f"{word}\t{reference_ms:.0f}\t{actual_ms:.0f}\t{error:+.0f}")
    print(f"Matched {len(errors)}/{len(reference)} reference words ({len(words)} produced)")
    if errors:
        print(f"Absolute start error (ms): p50={median(errors):.1f} "
              f"p95={percentile(errors, 0.95):.1f} max={max(errors):.1f}")


def slice_or_tile(pcm: bytes, seconds: float) -> bytes:
    """Build an exact-duration PCM16 mono buffer by slicing or repeating speech."""
    target_bytes = int(round(seconds * SAMPLE_RATE)) * 2
    if target_bytes <= 0:
        raise ValueError("Duration must be positive")
    repeats = (target_bytes + len(pcm) - 1) // len(pcm)
    return (pcm * repeats)[:target_bytes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_dir", type=Path)
    parser.add_argument("--repeat", type=int, default=3, help="Measured runs per fixture after warm-up")
    parser.add_argument("--cache-dir", type=Path, help="Pass an empty directory to measure fresh compilation")
    parser.add_argument(
        "--durations",
        type=float,
        nargs="*",
        default=[5.0, 30.0, 60.0],
        help="Speech durations (seconds) for steady-state latency/RTF benchmarks",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    pcm_by_name = {}
    for name in ("english-smoke", "english-timing", "french-timing"):
        with wave.open(str(args.fixture_dir / f"{name}.wav")) as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (
                SAMPLE_RATE, 1, 2, "NONE"
            ):
                parser.error(f"{name}.wav must be mono PCM16 at {SAMPLE_RATE} Hz")
            pcm_by_name[name] = wav.readframes(wav.getnframes())

    start = perf_counter()
    engine = load_engine(cache_dir=args.cache_dir)
    print(f"Engine startup: {perf_counter() - start:.3f} s", flush=True)

    start = perf_counter()
    engine.transcribe(pcm_by_name["english-smoke"])
    print(f"First inference (english-smoke): {perf_counter() - start:.3f} s", flush=True)

    for name, pcm in pcm_by_name.items():
        latencies = []
        for _ in range(args.repeat):
            start = perf_counter()
            transcript = engine.transcribe(pcm)
            latencies.append(perf_counter() - start)
        steady = median(latencies)
        print(f"\n{name}: audio={transcript.duration:.3f} s, steady median={steady:.3f} s, "
              f"RTF={steady / transcript.duration:.4f} "
              f"(runs={', '.join(f'{value:.3f}' for value in latencies)} s)")
        print(transcript.text)
        reference = args.fixture_dir / f"{name}.tsv"
        if reference.is_file():
            report_timing(reference, transcript.words)

    if args.durations:
        print("\nSteady-state speech duration sweep (tiled english-timing):")
        source_pcm = pcm_by_name["english-timing"]
        for seconds in args.durations:
            pcm = slice_or_tile(source_pcm, seconds)
            engine.transcribe(pcm)  # warm-up for this duration
            latencies = []
            for _ in range(args.repeat):
                start = perf_counter()
                transcript = engine.transcribe(pcm)
                latencies.append(perf_counter() - start)
            steady = median(latencies)
            print(f"  {seconds:6.1f} s: audio={transcript.duration:.3f} s, steady median={steady:.3f} s, "
                  f"RTF={steady / transcript.duration:.4f}, words={len(transcript.words)} "
                  f"(runs={', '.join(f'{value:.3f}' for value in latencies)} s)")


if __name__ == "__main__":
    main()
