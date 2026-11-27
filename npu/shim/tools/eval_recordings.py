"""End-to-end evaluation of the local Anarlog NPU STT shim on real WAV recordings."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import re
import sqlite3
from statistics import median
import time
import unicodedata
from urllib.parse import urlencode, urlparse, urlunparse
import wave

import httpx
import websockets

SAMPLE_RATE = 16_000
SAMPLE_BYTES = 2
STOP_DEADLINE_SECONDS = 4.5


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_rss_bytes(pid: int) -> tuple[int, int] | None:
    """Return (working_set_bytes, peak_working_set_bytes) for a Windows PID."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return None
        return int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize)
    finally:
        kernel32.CloseHandle(handle)


def normalize_tokens(text: str) -> list[str]:
    """Normalize text by casefolding and splitting into alphanumeric word tokens."""
    folded = unicodedata.normalize("NFC", text.casefold())
    return re.findall(r"[^\W_]+", folded, flags=re.UNICODE)


def strip_punct_tokens(text: str) -> list[str]:
    """Split on whitespace and strip punctuation from each token."""
    folded = unicodedata.normalize("NFC", text.casefold())
    out = []
    for tok in folded.split():
        cleaned = "".join(ch for ch in tok if ch.isalnum())
        if cleaned:
            out.append(cleaned)
    return out


def align_words(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """Edit-distance alignment returning (ref_idx, hyp_idx) pairs."""
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    cost[0] = list(range(m + 1))
    for i in range(1, n + 1):
        cost[i][0] = i
        ri = ref[i - 1]
        row = cost[i]
        prev = cost[i - 1]
        for j in range(1, m + 1):
            sub_cost = prev[j - 1] + (0 if ri == hyp[j - 1] else 1)
            del_cost = prev[j] + 1
            ins_cost = row[j - 1] + 1
            row[j] = sub_cost if sub_cost <= del_cost and sub_cost <= ins_cost else (
                del_cost if del_cost <= ins_cost else ins_cost
            )
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def compute_wer(ref: list[str], hyp: list[str]) -> dict:
    """Compute substitutions, deletions, insertions, total edits, and WER."""
    pairs = align_words(ref, hyp)
    subs = dels = ins = matches = 0
    for i, j in pairs:
        if i is None:
            ins += 1
        elif j is None:
            dels += 1
        elif ref[i] != hyp[j]:
            subs += 1
        else:
            matches += 1
    edits = subs + dels + ins
    ref_len = len(ref)
    wer = (edits / ref_len) if ref_len > 0 else (0.0 if len(hyp) == 0 else 1.0)
    return {
        "ref_words": ref_len,
        "hyp_words": len(hyp),
        "matches": matches,
        "subs": subs,
        "dels": dels,
        "ins": ins,
        "edits": edits,
        "wer": wer,
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = q * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (idx - lo) * (ordered[hi] - ordered[lo])


def read_wav_info(path: Path) -> tuple[int, int, int, int, bytes]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.getnframes()
        pcm = wf.readframes(frames)
    return ch, sw, sr, frames, pcm


def check_word_timing_invariants(words: list[dict], duration: float) -> dict:
    non_decreasing_start = True
    valid_span = True
    non_overlapping = True
    overlap_count = 0
    max_overlap_s = 0.0
    overlap_examples = []
    for idx, w in enumerate(words):
        s = float(w["start"])
        e = float(w["end"])
        if s > e + 1e-9:
            valid_span = False
        if idx > 0:
            prev_s = float(words[idx - 1]["start"])
            prev_e = float(words[idx - 1]["end"])
            if s + 1e-9 < prev_s:
                non_decreasing_start = False
            if s + 1e-9 < prev_e:
                non_overlapping = False
                overlap_count += 1
                ov = prev_e - s
                if ov > max_overlap_s:
                    max_overlap_s = ov
                if len(overlap_examples) < 5:
                    overlap_examples.append(
                        {"idx": idx, "prev_end": prev_e, "curr_start": s, "overlap_ms": round(ov * 1000, 2)}
                    )
    last_end = float(words[-1]["end"]) if words else 0.0
    last_end_le_duration = last_end <= duration + 1e-9
    return {
        "non_decreasing_start": non_decreasing_start,
        "valid_span": valid_span,
        "non_overlapping": non_overlapping,
        "overlap_count": overlap_count,
        "max_overlap_ms": round(max_overlap_s * 1000, 2),
        "overlap_examples": overlap_examples,
        "last_word_end": last_end,
        "last_word_end_le_duration": last_end_le_duration,
    }


def build_ws_url(
    base_url: str,
    *,
    channels: int,
    sample_rate: int = SAMPLE_RATE,
    multichannel: bool = False,
    model: str = "nova-3",
) -> str:
    parsed = urlparse(base_url)
    scheme = "ws" if parsed.scheme in ("", "http", "ws") else "wss"
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1/listen"):
        path = f"{path}/v1/listen"
    params = [
        ("encoding", "linear16"),
        ("sample_rate", str(sample_rate)),
        ("channels", str(channels)),
        ("multichannel", "true" if multichannel else "false"),
        ("interim_results", "true"),
        ("model", model),
        ("diarize", "true"),
        ("punctuate", "true"),
    ]
    return urlunparse((scheme, parsed.netloc, path, "", urlencode(params), ""))


def run_batch_eval(wav_paths: list[Path], base_url: str) -> dict:
    """Test 1: POST every WAV recording to /v1/listen."""
    url = f"{base_url.rstrip('/')}/v1/listen?diarize=true&punctuate=true"
    records = []
    errors = []
    with httpx.Client(timeout=180.0) as client:
        for wav_path in wav_paths:
            ch, sw, sr, frames, _ = read_wav_info(wav_path)
            audio_dur = frames / sr
            body = wav_path.read_bytes()
            t0 = time.perf_counter()
            resp = client.post(url, headers={"Content-Type": "audio/wav"}, content=body)
            latency_s = time.perf_counter() - t0
            if resp.status_code != 200:
                errors.append({"file_name": wav_path.name, "status_code": resp.status_code, "body": resp.text[:300]})
                continue
            payload = resp.json()
            meta_dur = float(payload["metadata"]["duration"])
            alt = payload["results"]["channels"][0]["alternatives"][0]
            transcript = alt["transcript"]
            words = alt["words"]
            invariants = check_word_timing_invariants(words, meta_dur)
            records.append(
                {
                    "file_name": wav_path.name,
                    "audio_duration_s": audio_dur,
                    "response_duration_s": meta_dur,
                    "latency_s": latency_s,
                    "rtf": latency_s / audio_dur if audio_dur > 0 else 0.0,
                    "transcript": transcript,
                    "word_count": len(words),
                    "words": words,
                    "invariants": invariants,
                }
            )
    return {
        "file_count": len(wav_paths),
        "completed_count": len(records),
        "errors": errors,
        "records": records,
    }


async def stream_wav_live(
    wav_path: Path,
    *,
    base_url: str,
    speed: float,
    chunk_ms: int = 100,
    multichannel: bool = False,
    finalize_before_close: bool = False,
    rss_pid: int | None = None,
    rss_interval_s: float = 10.0,
) -> dict:
    ch, sw, sr, frames, pcm = read_wav_info(wav_path)
    total_duration = frames / sr
    ws_url = build_ws_url(base_url, channels=ch, sample_rate=sr, multichannel=multichannel)
    frame_bytes = ch * sw
    chunk_frames = max(1, int(round(sr * chunk_ms / 1000.0)))
    chunk_bytes = chunk_frames * frame_bytes

    events: list[dict] = []
    send_times: list[tuple[float, float]] = []  # (audio_sec_sent, wall_elapsed)
    rss_samples: list[dict] = []
    finalize_sent_wall: float | None = None
    close_sent_wall: float | None = None
    ws_errors: list[dict] = []

    if rss_pid is not None:
        rss = get_process_rss_bytes(rss_pid)
        if rss:
            rss_samples.append({"wall_s": 0.0, "phase": "start", "rss_mib": rss[0] / (1024 * 1024), "peak_rss_mib": rss[1] / (1024 * 1024)})

    async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as ws:
        start_wall = time.monotonic()

        async def receiver() -> None:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                wall_rx = time.monotonic() - start_wall
                msg = json.loads(raw)
                if msg.get("type") == "Error":
                    ws_errors.append({"wall_s": wall_rx, "payload": msg})
                events.append({"wall_rx": wall_rx, "msg": msg})

        async def rss_sampler() -> None:
            if rss_pid is None or rss_interval_s <= 0:
                return
            while True:
                await asyncio.sleep(rss_interval_s)
                rss = get_process_rss_bytes(rss_pid)
                if rss:
                    rss_samples.append({
                        "wall_s": time.monotonic() - start_wall,
                        "phase": "during",
                        "rss_mib": rss[0] / (1024 * 1024),
                        "peak_rss_mib": rss[1] / (1024 * 1024),
                    })

        recv_task = asyncio.create_task(receiver())
        rss_task = asyncio.create_task(rss_sampler()) if (rss_pid is not None and total_duration / speed > 5.0) else None
        try:
            sent_frames = 0
            for off in range(0, len(pcm), chunk_bytes):
                chunk = pcm[off : off + chunk_bytes]
                await ws.send(chunk)
                sent_frames += len(chunk) // frame_bytes
                now_wall = time.monotonic() - start_wall
                send_times.append((sent_frames / sr, now_wall))
                target_wall = (sent_frames / sr) / speed
                sleep_for = target_wall - now_wall
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)

            if finalize_before_close:
                finalize_sent_wall = time.monotonic() - start_wall
                await ws.send(json.dumps({"type": "Finalize"}))
                # Wait until the single from_finalize marker arrives (or deadline + margin)
                deadline = time.monotonic() + STOP_DEADLINE_SECONDS + 2.0
                while time.monotonic() < deadline:
                    if any(
                        e["msg"].get("type") == "Results" and e["msg"].get("from_finalize") is True
                        for e in events
                    ):
                        break
                    await asyncio.sleep(0.02)

            close_sent_wall = time.monotonic() - start_wall
            await ws.send(json.dumps({"type": "CloseStream"}))
            await asyncio.wait_for(recv_task, timeout=STOP_DEADLINE_SECONDS + 5.0)
        finally:
            if rss_task is not None:
                rss_task.cancel()
                await asyncio.gather(rss_task, return_exceptions=True)
            if not recv_task.done():
                recv_task.cancel()
                await asyncio.gather(recv_task, return_exceptions=True)

    if rss_pid is not None:
        rss = get_process_rss_bytes(rss_pid)
        if rss:
            rss_samples.append({
                "wall_s": time.monotonic() - start_wall if "start_wall" in locals() else 0.0,
                "phase": "end",
                "rss_mib": rss[0] / (1024 * 1024),
                "peak_rss_mib": rss[1] / (1024 * 1024),
            })

    return {
        "file_name": wav_path.name,
        "channels": ch,
        "sample_rate": sr,
        "audio_duration_s": total_duration,
        "speed": speed,
        "events": events,
        "send_times": send_times,
        "finalize_sent_wall": finalize_sent_wall,
        "close_sent_wall": close_sent_wall,
        "ws_errors": ws_errors,
        "rss_samples": rss_samples,
    }


def _actual_send_wall(send_times: list[tuple[float, float]], target_audio_s: float) -> float:
    for audio_s, wall_s in send_times:
        if audio_s + 1e-6 >= target_audio_s:
            return wall_s
    return send_times[-1][1] if send_times else 0.0


def analyze_boundary_splits(
    batch_words: list[dict],
    live_slices: list[dict],
    batch_norm_fn=strip_punct_tokens,
) -> dict:
    """Quantify live vs batch WER and isolate edit errors occurring at slice cut boundaries."""
    b_tokens: list[str] = []
    b_spans: list[tuple[float, float]] = []
    for w in batch_words:
        for tok in batch_norm_fn(w["word"]):
            b_tokens.append(tok)
            b_spans.append((float(w["start"]), float(w["end"])))

    l_tokens: list[str] = []
    l_slice_idx: list[int] = []
    l_pos_in_slice: list[int] = []
    l_slice_len: list[int] = []
    cut_times: list[float] = []

    for s_idx, sl in enumerate(live_slices):
        sl_toks = []
        for w in sl["words"]:
            sl_toks.extend(batch_norm_fn(w["word"]))
        if not sl_toks and sl["transcript"].strip():
            sl_toks = batch_norm_fn(sl["transcript"])
        for p_idx, tok in enumerate(sl_toks):
            l_tokens.append(tok)
            l_slice_idx.append(s_idx)
            l_pos_in_slice.append(p_idx)
            l_slice_len.append(len(sl_toks))
        if s_idx < len(live_slices) - 1:
            cut_times.append(sl["slice_end"])

    # Check how many slice cuts fall inside or within +-150ms of a batch word
    cuts_inside_word = 0
    cuts_near_word = 0
    for t_cut in cut_times:
        if any(s < t_cut < e for s, e in b_spans):
            cuts_inside_word += 1
        if any((s - 0.15) <= t_cut <= (e + 0.15) for s, e in b_spans):
            cuts_near_word += 1

    pairs = align_words(b_tokens, l_tokens)
    wer_stats = compute_wer(b_tokens, l_tokens)

    # Attribute each edit to boundary vs interior
    boundary_edits = 0
    interior_edits = 0
    boundary_examples = []
    for idx_pair, (bi, lj) in enumerate(pairs):
        is_match = bi is not None and lj is not None and b_tokens[bi] == l_tokens[lj]
        if is_match:
            continue
        is_boundary = False
        if lj is not None:
            s_idx = l_slice_idx[lj]
            pos = l_pos_in_slice[lj]
            slen = l_slice_len[lj]
            if (s_idx > 0 and pos < 2) or (s_idx < len(live_slices) - 1 and pos >= slen - 2):
                is_boundary = True
        if not is_boundary and bi is not None:
            bs, be = b_spans[bi]
            if any((bs - 0.30) <= t_cut <= (be + 0.30) for t_cut in cut_times):
                is_boundary = True
        if is_boundary:
            boundary_edits += 1
            if len(boundary_examples) < 3:
                boundary_examples.append(
                    {
                        "ref": b_tokens[bi] if bi is not None else None,
                        "hyp": l_tokens[lj] if lj is not None else None,
                    }
                )
        else:
            interior_edits += 1

    return {
        "wer": wer_stats,
        "slice_count": len(live_slices),
        "cut_count": len(cut_times),
        "cuts_inside_batch_word": cuts_inside_word,
        "cuts_near_batch_word": cuts_near_word,
        "boundary_edits": boundary_edits,
        "interior_edits": interior_edits,
    }


def _slice_trigger_audio_s(slice_start: float, slice_dur: float, total_duration: float, is_last_in_channel: bool, slice_seconds: float = 20.0) -> float:
    """Audio timestamp (s) at which the shim's 20 s buffer filled enough to cut this slice."""
    if not is_last_in_channel:
        return min(total_duration, slice_start + slice_seconds)
    # Final flush happens at stream end (unless the final chunk itself hit slice_seconds)
    return slice_start + slice_dur


async def run_live_eval(
    wav_paths: list[Path],
    batch_by_name: dict[str, dict],
    *,
    base_url: str,
    speed: float,
    chunk_ms: int,
    speed_check_files: list[str] | None = None,
) -> dict:
    """Test 2: Stream every recording live and compare vs batch + report caption delays."""
    records = []
    all_delays: list[float] = []
    all_actual_delays: list[float] = []
    all_rt_equiv_delays: list[float] = []
    total_ref_words = 0
    total_edits = 0
    total_boundary_edits = 0
    total_interior_edits = 0
    total_cuts = 0
    total_cuts_inside = 0
    total_cuts_near = 0
    errors = []

    for wav_path in wav_paths:
        res = await stream_wav_live(
            wav_path,
            base_url=base_url,
            speed=speed,
            chunk_ms=chunk_ms,
            multichannel=False,
            finalize_before_close=False,
        )
        if res["ws_errors"]:
            errors.append({"file_name": wav_path.name, "ws_errors": res["ws_errors"]})

        raw_slices = [
            (ev["wall_rx"], ev["msg"])
            for ev in res["events"]
            if ev["msg"].get("type") == "Results" and not ev["msg"].get("from_finalize")
        ]
        metadata_msgs = [
            ev["msg"] for ev in res["events"] if ev["msg"].get("type") == "Metadata"
        ]

        live_slices = []
        for idx, (wall_rx, msg) in enumerate(raw_slices):
            alt = msg["channel"]["alternatives"][0]
            s_start = float(msg["start"])
            s_dur = float(msg["duration"])
            s_end = s_start + s_dur
            is_last = idx == len(raw_slices) - 1
            trig_audio = _slice_trigger_audio_s(s_start, s_dur, res["audio_duration_s"], is_last)
            lookahead_s = max(0.0, trig_audio - s_end)
            delay_sched = wall_rx - (s_end / speed)
            delay_actual = wall_rx - _actual_send_wall(res["send_times"], s_end)
            delay_rt_equiv = delay_actual + (1.0 - 1.0 / speed) * lookahead_s
            all_delays.append(delay_sched)
            all_actual_delays.append(delay_actual)
            all_rt_equiv_delays.append(delay_rt_equiv)
            live_slices.append(
                {
                    "slice_start": s_start,
                    "slice_duration": s_dur,
                    "slice_end": s_end,
                    "lookahead_s": lookahead_s,
                    "wall_rx": wall_rx,
                    "caption_delay_s": delay_sched,
                    "caption_delay_actual_s": delay_actual,
                    "caption_delay_rt_equiv_s": delay_rt_equiv,
                    "transcript": alt["transcript"],
                    "words": alt["words"],
                }
            )

        if not metadata_msgs:
            errors.append({"file_name": wav_path.name, "error": "Missing Metadata message"})

        live_transcript = " ".join(s["transcript"].strip() for s in live_slices if s["transcript"].strip())
        batch_rec = batch_by_name[wav_path.name]
        b_analysis = analyze_boundary_splits(batch_rec["words"], live_slices)
        w_stat = b_analysis["wer"]

        total_ref_words += w_stat["ref_words"]
        total_edits += w_stat["edits"]
        total_boundary_edits += b_analysis["boundary_edits"]
        total_interior_edits += b_analysis["interior_edits"]
        total_cuts += b_analysis["cut_count"]
        total_cuts_inside += b_analysis["cuts_inside_batch_word"]
        total_cuts_near += b_analysis["cuts_near_batch_word"]

        records.append(
            {
                "file_name": wav_path.name,
                "audio_duration_s": res["audio_duration_s"],
                "metadata_duration_s": metadata_msgs[0]["duration"] if metadata_msgs else None,
                "live_transcript": live_transcript,
                "slice_count": len(live_slices),
                "slices": live_slices,
                "vs_batch": b_analysis,
                "ws_error_count": len(res["ws_errors"]),
            }
        )

    return {
        "speed": speed,
        "file_count": len(wav_paths),
        "errors": errors,
        "pooled_wer_vs_batch": (total_edits / total_ref_words) if total_ref_words else 0.0,
        "total_ref_words": total_ref_words,
        "total_edits": total_edits,
        "total_cuts": total_cuts,
        "cuts_inside_batch_word": total_cuts_inside,
        "cuts_near_batch_word": total_cuts_near,
        "boundary_edits": total_boundary_edits,
        "interior_edits": total_interior_edits,
        "caption_delay_s": {
            "count": len(all_delays),
            "p50": percentile(all_delays, 0.50),
            "p95": percentile(all_delays, 0.95),
            "max": max(all_delays) if all_delays else 0.0,
            "actual_send_p50": percentile(all_actual_delays, 0.50),
            "actual_send_p95": percentile(all_actual_delays, 0.95),
            "actual_send_max": max(all_actual_delays) if all_actual_delays else 0.0,
            "rt_equiv_p50": percentile(all_rt_equiv_delays, 0.50),
            "rt_equiv_p95": percentile(all_rt_equiv_delays, 0.95),
            "rt_equiv_max": max(all_rt_equiv_delays) if all_rt_equiv_delays else 0.0,
        },
        "records": records,
    }


def run_handy_comparison(history_db: Path, batch_by_name: dict[str, dict]) -> dict:
    """Test 3: Compare batch output against Handy history.db reference transcripts."""
    con = sqlite3.connect(f"file:{history_db}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT file_name, transcription_text FROM transcription_history ORDER BY file_name"
        ).fetchall()
    finally:
        con.close()

    per_file = []
    total_ref = 0
    total_edits = 0
    total_subs = 0
    total_dels = 0
    total_ins = 0
    missing = []
    for file_name, ref_text in rows:
        if file_name not in batch_by_name:
            missing.append(file_name)
            continue
        batch_text = batch_by_name[file_name]["transcript"]
        ref_toks = strip_punct_tokens(ref_text)
        hyp_toks = strip_punct_tokens(batch_text)
        w = compute_wer(ref_toks, hyp_toks)
        total_ref += w["ref_words"]
        total_edits += w["edits"]
        total_subs += w["subs"]
        total_dels += w["dels"]
        total_ins += w["ins"]
        per_file.append({"file_name": file_name, **w})

    per_file_sorted = sorted(per_file, key=lambda r: r["wer"], reverse=True)
    return {
        "matched_files": len(per_file),
        "missing_files": missing,
        "overall_wer": (total_edits / total_ref) if total_ref else 0.0,
        "total_ref_words": total_ref,
        "total_edits": total_edits,
        "total_subs": total_subs,
        "total_dels": total_dels,
        "total_ins": total_ins,
        "worst_files": per_file_sorted[:10],
        "per_file": per_file,
    }


def _evaluate_meeting_turns(
    turns: list[dict],
    words_by_channel: dict[int, list[dict]],
    batch_by_name: dict[str, dict],
) -> dict:
    """Verify per-turn placement, WER, word start timing (+-1s), and cross-channel leakage."""
    turn_reports = []
    all_abs_errors: list[float] = []
    timing_violations: list[dict] = []
    total_ref_words = 0
    total_edits = 0

    for turn in turns:
        ch = int(turn["channel"])
        t_start = float(turn["start_seconds"])
        t_end = float(turn["end_seconds"])
        src_rec = batch_by_name[turn["file_name"]]

        ref_words = []
        ref_toks = []
        for w in src_rec["words"]:
            for tok in strip_punct_tokens(w["word"]):
                ref_words.append((tok, t_start + float(w["start"])))
                ref_toks.append(tok)

        # Words on this channel falling within [t_start - 1.5, t_end + 1.5]
        ch_words = [
            w for w in words_by_channel.get(ch, [])
            if (t_start - 1.5) <= float(w["start"]) <= (t_end + 1.5)
        ]
        hyp_words = []
        hyp_toks = []
        for w in ch_words:
            for tok in strip_punct_tokens(w["word"]):
                hyp_words.append((tok, float(w["start"])))
                hyp_toks.append(tok)

        pairs = align_words(ref_toks, hyp_toks)
        w_stat = compute_wer(ref_toks, hyp_toks)
        total_ref_words += w_stat["ref_words"]
        total_edits += w_stat["edits"]

        turn_errors = []
        for i, j in pairs:
            if i is not None and j is not None and ref_toks[i] == hyp_toks[j]:
                err = hyp_words[j][1] - ref_words[i][1]
                abs_err = abs(err)
                turn_errors.append(abs_err)
                all_abs_errors.append(abs_err)
                if abs_err > 1.0:
                    timing_violations.append(
                        {
                            "turn_index": turn["turn_index"],
                            "channel": ch,
                            "file_name": turn["file_name"],
                            "expected_start": round(ref_words[i][1], 3),
                            "actual_start": round(hyp_words[j][1], 3),
                            "abs_error_s": round(abs_err, 3),
                        }
                    )

        turn_reports.append(
            {
                "turn_index": turn["turn_index"],
                "channel": ch,
                "file_name": turn["file_name"],
                "start_seconds": t_start,
                "end_seconds": t_end,
                "overlaps_previous": turn["overlaps_previous"],
                "crosses_600s": t_start < 600.0 < t_end,
                "wer": w_stat,
                "matched_words": len(turn_errors),
                "max_abs_start_error_s": max(turn_errors) if turn_errors else None,
                "p95_abs_start_error_s": percentile(turn_errors, 0.95) if turn_errors else None,
            }
        )

    # Cross-channel leakage: words on channel c whose start is > 1.0s away from all turns on channel c
    turns_by_ch = {0: [t for t in turns if t["channel"] == 0], 1: [t for t in turns if t["channel"] == 1]}
    leakage = {0: 0, 1: 0}
    for ch in (0, 1):
        for w in words_by_channel.get(ch, []):
            ws = float(w["start"])
            if not any((t["start_seconds"] - 1.0) <= ws <= (t["end_seconds"] + 1.0) for t in turns_by_ch[ch]):
                leakage[ch] += 1

    return {
        "turn_count": len(turns),
        "pooled_wer": (total_edits / total_ref_words) if total_ref_words else 0.0,
        "total_ref_words": total_ref_words,
        "total_edits": total_edits,
        "timing_abs_error_s": {
            "count": len(all_abs_errors),
            "p50": percentile(all_abs_errors, 0.50),
            "p95": percentile(all_abs_errors, 0.95),
            "max": max(all_abs_errors) if all_abs_errors else 0.0,
        },
        "timing_violations_over_1s": len(timing_violations),
        "timing_violation_examples": timing_violations[:10],
        "cross_channel_leak_words": leakage,
        "turns": turn_reports,
    }


async def run_meeting_eval(
    meeting_wav: Path,
    sidecar_path: Path,
    batch_by_name: dict[str, dict],
    *,
    base_url: str,
    speed: float,
    chunk_ms: int,
    server_pid: int | None,
) -> dict:
    """Test 4 & 5: Batch multichannel + Live multichannel with Finalize/CloseStream + RSS stability."""
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    turns = sidecar["turns"]

    # 4a. Batch multichannel
    batch_url = f"{base_url.rstrip('/')}/v1/listen?multichannel=true&diarize=true&punctuate=true"
    wav_bytes = meeting_wav.read_bytes()
    t0 = time.perf_counter()
    with httpx.Client(timeout=300.0) as client:
        resp = client.post(batch_url, headers={"Content-Type": "audio/wav"}, content=wav_bytes)
    batch_latency_s = time.perf_counter() - t0
    if resp.status_code != 200:
        raise RuntimeError(f"Meeting batch failed: {resp.status_code} {resp.text[:300]}")
    batch_payload = resp.json()
    batch_channels = batch_payload["results"]["channels"]
    batch_words_by_ch = {
        idx: ch_obj["alternatives"][0]["words"]
        for idx, ch_obj in enumerate(batch_channels)
    }
    batch_eval = _evaluate_meeting_turns(turns, batch_words_by_ch, batch_by_name)

    # 4b. Live multichannel + Finalize + CloseStream + Test 5 RSS monitoring
    live_res = await stream_wav_live(
        meeting_wav,
        base_url=base_url,
        speed=speed,
        chunk_ms=chunk_ms,
        multichannel=True,
        finalize_before_close=True,
        rss_pid=server_pid,
        rss_interval_s=10.0,
    )

    live_words_by_ch: dict[int, list[dict]] = {0: [], 1: []}
    finalize_markers: list[dict] = []
    metadata_msgs: list[dict] = []
    results_before_finalize: list[dict] = []
    results_after_finalize: list[dict] = []
    seen_finalize = False

    for ev in live_res["events"]:
        msg = ev["msg"]
        mtype = msg.get("type")
        if mtype == "Metadata":
            metadata_msgs.append({"wall_rx": ev["wall_rx"], "msg": msg})
        elif mtype == "Results":
            if msg.get("from_finalize") is True:
                finalize_markers.append({"wall_rx": ev["wall_rx"], "msg": msg})
                seen_finalize = True
            else:
                ch_idx = int(msg["channel_index"][0])
                alt = msg["channel"]["alternatives"][0]
                live_words_by_ch[ch_idx].extend(alt["words"])
                rec = {
                    "wall_rx": ev["wall_rx"],
                    "channel": ch_idx,
                    "start": float(msg["start"]),
                    "duration": float(msg["duration"]),
                    "word_count": len(alt["words"]),
                    "transcript_len": len(alt["transcript"].strip()),
                }
                if seen_finalize:
                    results_after_finalize.append(rec)
                else:
                    results_before_finalize.append(rec)

    live_eval = _evaluate_meeting_turns(turns, live_words_by_ch, batch_by_name)

    # Check final turn of BOTH channels delivered before the single from_finalize marker
    final_turn_by_ch = {}
    for ch in (0, 1):
        ch_turns = [t for t in turns if t["channel"] == ch]
        final_turn = ch_turns[-1]
        # Verify turn words exist in live_words_by_ch[ch] AND last Results on ch arrived before finalize marker
        ch_before = [r for r in results_before_finalize if r["channel"] == ch and r["word_count"] > 0]
        last_covered_end = max((r["start"] + r["duration"] for r in ch_before), default=0.0)
        final_turn_report = next(tr for tr in live_eval["turns"] if tr["turn_index"] == final_turn["turn_index"])
        final_turn_by_ch[str(ch)] = {
            "turn_index": final_turn["turn_index"],
            "turn_end_seconds": final_turn["end_seconds"],
            "last_result_end_before_finalize": last_covered_end,
            "delivered_before_finalize": (
                last_covered_end >= final_turn["end_seconds"] - 0.5
                and final_turn_report["matched_words"] > 0
            ),
            "turn_wer": final_turn_report["wer"]["wer"],
        }

    finalize_latency_s = (
        finalize_markers[0]["wall_rx"] - live_res["finalize_sent_wall"]
        if finalize_markers and live_res["finalize_sent_wall"] is not None
        else None
    )
    close_to_metadata_s = (
        metadata_msgs[0]["wall_rx"] - live_res["close_sent_wall"]
        if metadata_msgs and live_res["close_sent_wall"] is not None
        else None
    )

    rss_samples = live_res["rss_samples"]
    rss_start = rss_samples[0]["rss_mib"] if rss_samples else None
    rss_end = rss_samples[-1]["rss_mib"] if rss_samples else None
    rss_max = max((s["rss_mib"] for s in rss_samples), default=None)

    return {
        "sidecar_duration_s": sidecar["duration_seconds"],
        "turn_count": sidecar["turn_count"],
        "batch": {
            "latency_s": batch_latency_s,
            "rtf": batch_latency_s / sidecar["duration_seconds"],
            "metadata": batch_payload["metadata"],
            "eval": batch_eval,
        },
        "live": {
            "speed": speed,
            "finalize_marker_count": len(finalize_markers),
            "finalize_latency_s": finalize_latency_s,
            "finalize_within_deadline": finalize_latency_s is not None and finalize_latency_s <= STOP_DEADLINE_SECONDS,
            "results_after_finalize_count": len(results_after_finalize),
            "final_turn_by_channel_before_finalize": final_turn_by_ch,
            "metadata_count": len(metadata_msgs),
            "metadata": metadata_msgs[0]["msg"] if metadata_msgs else None,
            "close_to_metadata_s": close_to_metadata_s,
            "close_within_deadline": close_to_metadata_s is not None and close_to_metadata_s <= STOP_DEADLINE_SECONDS,
            "ws_errors": live_res["ws_errors"],
            "eval": live_eval,
        },
        "stability": {
            "server_pid": server_pid,
            "rss_start_mib": round(rss_start, 2) if rss_start is not None else None,
            "rss_end_mib": round(rss_end, 2) if rss_end is not None else None,
            "rss_max_mib": round(rss_max, 2) if rss_max is not None else None,
            "rss_delta_mib": round(rss_end - rss_start, 2) if (rss_start is not None and rss_end is not None) else None,
            "rss_samples": rss_samples,
            "error_count": len(live_res["ws_errors"]),
        },
    }


async def run_all(args: argparse.Namespace) -> dict:
    wav_paths = sorted(args.recordings_dir.glob("*.wav"))
    if not wav_paths:
        raise SystemExit(f"No WAV files found in {args.recordings_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"recordings_count": len(wav_paths)}

    if args.server_pid is not None:
        rss0 = get_process_rss_bytes(args.server_pid)
        if rss0:
            report["initial_rss_mib"] = round(rss0[0] / (1024 * 1024), 2)

    print(f"[1/4] Running Batch evaluation on {len(wav_paths)} files...", flush=True)
    batch_res = run_batch_eval(wav_paths, args.base_url)
    (args.out_dir / "batch_results.json").write_text(json.dumps(batch_res, indent=2), encoding="utf-8")
    batch_by_name = {r["file_name"]: r for r in batch_res["records"]}

    print(f"[2/4] Running Live evaluation on {len(wav_paths)} files at {args.live_speed}x...", flush=True)
    live_res = await run_live_eval(
        wav_paths,
        batch_by_name,
        base_url=args.base_url,
        speed=args.live_speed,
        chunk_ms=args.chunk_ms,
    )
    (args.out_dir / "live_results.json").write_text(json.dumps(live_res, indent=2), encoding="utf-8")

    handy_res = None
    if args.history_db and args.history_db.is_file():
        print(f"[3/4] Comparing Batch output vs Handy reference DB...", flush=True)
        handy_res = run_handy_comparison(args.history_db, batch_by_name)
        (args.out_dir / "handy_comparison.json").write_text(json.dumps(handy_res, indent=2), encoding="utf-8")

    meeting_res = None
    if args.meeting_wav and args.meeting_sidecar and args.meeting_wav.is_file() and args.meeting_sidecar.is_file():
        print(f"[4/4] Running Simulated Meeting evaluation (batch + live at {args.meeting_speed}x)...", flush=True)
        meeting_res = await run_meeting_eval(
            args.meeting_wav,
            args.meeting_sidecar,
            batch_by_name,
            base_url=args.base_url,
            speed=args.meeting_speed,
            chunk_ms=args.chunk_ms,
            server_pid=args.server_pid,
        )
        (args.out_dir / "meeting_results.json").write_text(json.dumps(meeting_res, indent=2), encoding="utf-8")

    summary = {
        "test1_batch": {
            "files": batch_res["completed_count"],
            "errors": len(batch_res["errors"]),
            "total_audio_s": round(sum(r["audio_duration_s"] for r in batch_res["records"]), 2),
            "total_latency_s": round(sum(r["latency_s"] for r in batch_res["records"]), 2),
            "median_rtf": round(median(r["rtf"] for r in batch_res["records"]), 4),
            "non_decreasing_start_all": all(r["invariants"]["non_decreasing_start"] for r in batch_res["records"]),
            "valid_span_all": all(r["invariants"]["valid_span"] for r in batch_res["records"]),
            "non_overlapping_all": all(r["invariants"]["non_overlapping"] for r in batch_res["records"]),
            "total_overlaps": sum(r["invariants"]["overlap_count"] for r in batch_res["records"]),
            "files_with_overlaps": [
                {"file_name": r["file_name"], **r["invariants"]}
                for r in batch_res["records"]
                if not r["invariants"]["non_overlapping"]
            ],
            "last_word_end_le_duration_all": all(
                r["invariants"]["last_word_end_le_duration"] for r in batch_res["records"]
            ),
        },
        "test2_live": {
            "speed": live_res["speed"],
            "files": live_res["file_count"],
            "errors": len(live_res["errors"]),
            "pooled_wer_vs_batch": round(live_res["pooled_wer_vs_batch"], 5),
            "total_ref_words": live_res["total_ref_words"],
            "total_edits": live_res["total_edits"],
            "total_cuts": live_res["total_cuts"],
            "cuts_inside_batch_word": live_res["cuts_inside_batch_word"],
            "cuts_near_batch_word": live_res["cuts_near_batch_word"],
            "boundary_edits": live_res["boundary_edits"],
            "interior_edits": live_res["interior_edits"],
            "caption_delay_s": {k: round(v, 4) for k, v in live_res["caption_delay_s"].items()},
            "worst_wer_files": [
                {"file_name": r["file_name"], "wer": round(r["vs_batch"]["wer"]["wer"], 4), "edits": r["vs_batch"]["wer"]["edits"]}
                for r in sorted(live_res["records"], key=lambda x: x["vs_batch"]["wer"]["wer"], reverse=True)[:5]
            ],
        },
        "test3_handy": (
            {
                "matched_files": handy_res["matched_files"],
                "overall_wer": round(handy_res["overall_wer"], 5),
                "total_ref_words": handy_res["total_ref_words"],
                "total_edits": handy_res["total_edits"],
                "worst_files": [
                    {"file_name": w["file_name"], "wer": round(w["wer"], 4), "edits": w["edits"], "ref_words": w["ref_words"]}
                    for w in handy_res["worst_files"][:5]
                ],
            }
            if handy_res
            else None
        ),
        "test4_meeting": (
            {
                "duration_s": meeting_res["sidecar_duration_s"],
                "turn_count": meeting_res["turn_count"],
                "batch_latency_s": round(meeting_res["batch"]["latency_s"], 3),
                "batch_pooled_wer": round(meeting_res["batch"]["eval"]["pooled_wer"], 5),
                "batch_timing_abs_error_s": {k: round(v, 4) for k, v in meeting_res["batch"]["eval"]["timing_abs_error_s"].items()},
                "batch_timing_violations_over_1s": meeting_res["batch"]["eval"]["timing_violations_over_1s"],
                "batch_cross_channel_leak": meeting_res["batch"]["eval"]["cross_channel_leak_words"],
                "live_pooled_wer": round(meeting_res["live"]["eval"]["pooled_wer"], 5),
                "live_timing_abs_error_s": {k: round(v, 4) for k, v in meeting_res["live"]["eval"]["timing_abs_error_s"].items()},
                "live_timing_violations_over_1s": meeting_res["live"]["eval"]["timing_violations_over_1s"],
                "live_cross_channel_leak": meeting_res["live"]["eval"]["cross_channel_leak_words"],
                "finalize_marker_count": meeting_res["live"]["finalize_marker_count"],
                "finalize_latency_s": round(meeting_res["live"]["finalize_latency_s"], 4)
                if meeting_res["live"]["finalize_latency_s"] is not None
                else None,
                "finalize_within_deadline": meeting_res["live"]["finalize_within_deadline"],
                "final_turn_by_channel_before_finalize": meeting_res["live"]["final_turn_by_channel_before_finalize"],
                "metadata_count": meeting_res["live"]["metadata_count"],
                "close_to_metadata_s": round(meeting_res["live"]["close_to_metadata_s"], 4)
                if meeting_res["live"]["close_to_metadata_s"] is not None
                else None,
                "close_within_deadline": meeting_res["live"]["close_within_deadline"],
            }
            if meeting_res
            else None
        ),
        "test5_stability": meeting_res["stability"] if meeting_res else None,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings_dir", type=Path, help="Directory of mono 16 kHz PCM16 WAV files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for eval JSON/reports")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765", help="Running shim base URL")
    parser.add_argument("--history-db", type=Path, default=None, help="Read-only copy of Handy history.db")
    parser.add_argument("--meeting-wav", type=Path, default=None, help="Stereo meeting WAV path")
    parser.add_argument("--meeting-sidecar", type=Path, default=None, help="Meeting ground-truth sidecar JSON")
    parser.add_argument("--live-speed", type=float, default=5.0, help="Replay speed multiplier for Test 2")
    parser.add_argument("--meeting-speed", type=float, default=4.0, help="Replay speed multiplier for Test 4")
    parser.add_argument("--chunk-ms", type=int, default=100, help="WebSocket audio chunk size in ms")
    parser.add_argument("--server-pid", type=int, default=None, help="Shim server PID for RSS tracking")
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
