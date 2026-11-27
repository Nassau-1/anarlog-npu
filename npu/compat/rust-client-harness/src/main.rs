use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::{Duration, Instant};

use anlg_language::{ISO639, Language};
use anlg_transcript::{TranscriptDelta, TranscriptProcessor};
use anlg_ws_client::client::WebSocketConnectPolicy;
use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use owhisper_client::{
    AdapterKind, BatchClient, DeepgramAdapter, FinalizeHandle, ListenClient,
    ListenClientDualInput, RealtimeSttAdapter,
};
use owhisper_interface::batch::Response as BatchResponse;
use owhisper_interface::stream::{Extra, StreamResponse};
use owhisper_interface::{ListenParams, MixedMessage};

const SAMPLE_RATE: u32 = 16_000;
const CHUNK_MS: u64 = 100;
const CHUNK_SAMPLES: usize = (SAMPLE_RATE as usize * CHUNK_MS as usize) / 1000; // 1600 samples = 3200 bytes

// Mirrored constants from crates/listener-core/src/actors/listener/mod.rs and stream.rs
const LISTEN_STREAM_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const FINALIZE_STREAM_TIMEOUT: Duration = Duration::from_secs(5);
const FINALIZE_HANDLE_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_FINAL_RESPONSES: usize = 64;
const TRANSCRIPT_PROGRESS_TIMEOUT: Duration = Duration::from_secs(30);
const MIN_ACTIVE_AUDIO_SAMPLES: usize = SAMPLE_RATE as usize * 5;
const MAX_UNFINALIZED_AUDIO_SAMPLES: usize = SAMPLE_RATE as usize * 90;

/// Mirrored verbatim from crates/listener-core/src/actors/listener/stream.rs:17-134
struct StreamProgress {
    last_progress_at: Instant,
    last_response_at: Instant,
    last_partials_hash: Option<u64>,
    active_samples: usize,
    unfinalized_samples: usize,
    max_secs_since_progress: f64,
}

impl StreamProgress {
    fn new(now: Instant) -> Self {
        Self {
            last_progress_at: now,
            last_response_at: now,
            last_partials_hash: None,
            active_samples: 0,
            unfinalized_samples: 0,
            max_secs_since_progress: 0.0,
        }
    }

    fn observe_audio(&mut self, samples: usize, now: Instant) -> bool {
        self.active_samples = self.active_samples.saturating_add(samples);
        self.unfinalized_samples = self.unfinalized_samples.saturating_add(samples);
        let since_progress = now.duration_since(self.last_progress_at).as_secs_f64();
        if self.active_samples >= MIN_ACTIVE_AUDIO_SAMPLES && since_progress > self.max_secs_since_progress {
            self.max_secs_since_progress = since_progress;
        }
        self.no_progress(now) || self.unfinalized_samples >= MAX_UNFINALIZED_AUDIO_SAMPLES
    }

    fn observe_response(&mut self, now: Instant) {
        self.last_response_at = now;
    }

    fn no_progress(&self, now: Instant) -> bool {
        self.active_samples >= MIN_ACTIVE_AUDIO_SAMPLES
            && now.duration_since(self.last_progress_at) >= TRANSCRIPT_PROGRESS_TIMEOUT
    }

    fn observe_delta(&mut self, delta: &TranscriptDelta, now: Instant) {
        let finalized = delta
            .new_words
            .iter()
            .any(|word| !word.text.trim().is_empty());
        let mut partials_hash = None;
        let mut hasher = DefaultHasher::new();
        for word in delta
            .partials
            .iter()
            .filter(|word| !word.text.trim().is_empty())
        {
            (&word.text, word.start_ms, word.end_ms, word.channel).hash(&mut hasher);
            partials_hash = Some(hasher.finish());
        }
        if finalized || (partials_hash.is_some() && partials_hash != self.last_partials_hash) {
            let since_progress = now.duration_since(self.last_progress_at).as_secs_f64();
            if since_progress > self.max_secs_since_progress {
                self.max_secs_since_progress = since_progress;
            }
            self.last_progress_at = now;
            self.active_samples = 0;
        }
        self.last_partials_hash = partials_hash;
        if finalized {
            self.unfinalized_samples = 0;
        }
    }
}

fn active_audio_samples(audio: &[u8]) -> usize {
    let samples = audio.len() / 2;
    if samples == 0 {
        return 0;
    }
    let energy = audio
        .chunks_exact(2)
        .map(|bytes| {
            let sample = f64::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32768.0;
            sample * sample
        })
        .sum::<f64>();

    if energy / samples as f64 >= 0.005_f64.powi(2) {
        samples
    } else {
        0
    }
}

/// Mirrored from crates/listener-core/src/actors/listener/adapters.rs:545-551
fn desktop_connect_policy() -> WebSocketConnectPolicy {
    WebSocketConnectPolicy {
        connect_timeout: Duration::from_secs(4),
        max_attempts: 1,
        retry_delay: Duration::from_secs(1),
    }
}

/// Mirrored from crates/listener-core/src/actors/listener/adapters.rs:490-509
fn build_live_listen_params(model: &str, languages: Vec<Language>) -> ListenParams {
    let custom_query = HashMap::from([("redemption_time_ms".to_string(), "400".to_string())]);
    ListenParams {
        model: Some(model.to_string()),
        languages,
        sample_rate: SAMPLE_RATE,
        keywords: vec![],
        num_speakers: None,
        max_speakers: None,
        mic_num_speakers: None,
        custom_query: Some(custom_query),
        ..Default::default()
    }
}

/// Mirrored from crates/listener2-core/src/batch/mod.rs:306-323
fn build_batch_listen_params(
    model: &str,
    channels: u8,
    sample_rate: u32,
    languages: Vec<Language>,
) -> ListenParams {
    ListenParams {
        model: Some(model.to_string()),
        channels,
        sample_rate,
        languages,
        keywords: vec![],
        num_speakers: None,
        min_speakers: None,
        max_speakers: None,
        mic_num_speakers: None,
        custom_query: None,
    }
}

/// Mirrored from crates/listener-core/src/actors/listener/stream.rs:225-311
#[derive(Debug)]
enum CollectStopReason {
    FromFinalizeMarker,
    MaxFinalResponses,
    StreamEnded,
    StreamError(String),
    Timeout,
}

async fn collect_final_responses<S, E, H>(
    mut listen_stream: Pin<&mut S>,
    handle: &H,
    offset_secs: f64,
    extra: &Extra,
    initial_response: Option<StreamResponse>,
) -> Result<(Vec<StreamResponse>, CollectStopReason, bool)>
where
    S: Stream<Item = std::result::Result<StreamResponse, E>>,
    E: std::fmt::Debug,
    H: FinalizeHandle,
{
    let finalize_timed_out = tokio::time::timeout(FINALIZE_HANDLE_TIMEOUT, handle.finalize())
        .await
        .is_err();

    let expected_count = handle.expected_finalize_count();
    let mut responses = initial_response.into_iter().collect::<Vec<_>>();
    let mut finalize_count = responses
        .iter()
        .filter(|response| is_from_finalize(response))
        .count();

    if expected_count > 0 && finalize_count >= expected_count {
        return Ok((
            responses,
            CollectStopReason::FromFinalizeMarker,
            finalize_timed_out,
        ));
    }

    let finalize_timeout = tokio::time::sleep(FINALIZE_STREAM_TIMEOUT);
    tokio::pin!(finalize_timeout);

    let stop_reason = loop {
        tokio::select! {
            _ = &mut finalize_timeout => {
                break CollectStopReason::Timeout;
            }
            result = listen_stream.next() => {
                match result {
                    Some(Ok(mut response)) => {
                        if is_from_finalize(&response) {
                            finalize_count += 1;
                        }
                        response.apply_offset(offset_secs);
                        response.set_extra(extra);
                        responses.push(response);

                        if expected_count > 0 && finalize_count >= expected_count {
                            break CollectStopReason::FromFinalizeMarker;
                        }
                        if responses.len() >= MAX_FINAL_RESPONSES {
                            break CollectStopReason::MaxFinalResponses;
                        }
                    }
                    Some(Err(error)) => {
                        break CollectStopReason::StreamError(format!("{error:?}"));
                    }
                    None => {
                        break CollectStopReason::StreamEnded;
                    }
                }
            }
        }
    };

    Ok((responses, stop_reason, finalize_timed_out))
}

fn is_from_finalize(response: &StreamResponse) -> bool {
    matches!(
        response,
        StreamResponse::TranscriptResponse {
            from_finalize: true,
            ..
        }
    )
}

/// Bursts of a tone separated by short pauses, so energy-based slicing and the fake
/// engine (one word per 0.5 s of non-silent audio) behave like they do on speech.
fn synth_speech_like(seconds: f64, freq_hz: f64) -> Vec<i16> {
    let total = (seconds * SAMPLE_RATE as f64) as usize;
    (0..total)
        .map(|i| {
            let t = i as f64 / SAMPLE_RATE as f64;
            let in_pause = (t % 2.0) > 1.6;
            if in_pause {
                0
            } else {
                (3000.0 * (2.0 * std::f64::consts::PI * freq_hz * t).sin()) as i16
            }
        })
        .collect()
}

fn read_mono_pcm16_wav(path: &Path) -> Result<Vec<i16>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1 && spec.sample_rate == SAMPLE_RATE && spec.bits_per_sample == 16,
        "unexpected WAV spec for {}: {:?}",
        path.display(),
        spec
    );
    let samples = reader
        .samples::<i16>()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(samples)
}

fn write_wav(path: &Path, channels: u16, interleaved_samples: &[i16]) -> Result<()> {
    let spec = hound::WavSpec {
        channels,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &sample in interleaved_samples {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(())
}

fn build_stereo_wav(ch0: &[i16], ch1: &[i16], path: &Path) -> Result<f64> {
    let frames = ch0.len().max(ch1.len());
    let mut interleaved = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        interleaved.push(ch0.get(i).copied().unwrap_or(0));
        interleaved.push(ch1.get(i).copied().unwrap_or(0));
    }
    write_wav(path, 2, &interleaved)?;
    Ok(frames as f64 / SAMPLE_RATE as f64)
}

fn tile_samples(src: &[i16], total_samples: usize) -> Vec<i16> {
    src.iter().copied().cycle().take(total_samples).collect()
}

fn pcm16_to_le_bytes(samples: &[i16]) -> Bytes {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    Bytes::from(bytes)
}

fn validate_batch_response(
    label: &str,
    resp: &BatchResponse,
    expected_channels: usize,
    expected_duration_s: f64,
) -> Result<()> {
    ensure!(
        resp.results.channels.len() == expected_channels,
        "[{label}] expected {expected_channels} channels, got {}",
        resp.results.channels.len()
    );
    let meta_channels = resp
        .metadata
        .get("channels")
        .and_then(|v| v.as_u64())
        .context("missing metadata.channels")?;
    ensure!(
        meta_channels as usize == expected_channels,
        "[{label}] metadata.channels={meta_channels}, expected {expected_channels}"
    );
    let meta_duration = resp
        .metadata
        .get("duration")
        .and_then(|v| v.as_f64())
        .context("missing metadata.duration")?;
    ensure!(
        (meta_duration - expected_duration_s).abs() < 0.05,
        "[{label}] metadata.duration={meta_duration}, expected ~{expected_duration_s}"
    );

    for (ch_idx, ch) in resp.results.channels.iter().enumerate() {
        ensure!(
            !ch.alternatives.is_empty(),
            "[{label}] ch{ch_idx} has no alternatives"
        );
        let alt = &ch.alternatives[0];
        ensure!(
            !alt.transcript.trim().is_empty(),
            "[{label}] ch{ch_idx} transcript is empty"
        );
        ensure!(
            !alt.words.is_empty(),
            "[{label}] ch{ch_idx} words list is empty"
        );
        let mut prev_start = -1.0_f64;
        for (wi, w) in alt.words.iter().enumerate() {
            ensure!(
                w.channel == ch_idx as i32,
                "[{label}] ch{ch_idx} word[{wi}] has channel={}, expected {ch_idx}",
                w.channel
            );
            ensure!(
                w.start >= 0.0 && w.start <= w.end && w.end <= expected_duration_s + 0.1,
                "[{label}] ch{ch_idx} word[{wi}] {:?} insane times: start={}, end={}, dur={}",
                w.word,
                w.start,
                w.end,
                expected_duration_s
            );
            ensure!(
                w.start + 1e-6 >= prev_start,
                "[{label}] ch{ch_idx} word[{wi}] non-monotonic: prev_start={prev_start}, start={}",
                w.start
            );
            prev_start = w.start;
        }
        println!(
            "  [batch:{label}] ch{ch_idx}: {} words, transcript={:?}, first_word=({:?}, {:.3}..{:.3}), last_word=({:?}, {:.3}..{:.3})",
            alt.words.len(),
            alt.transcript,
            alt.words.first().unwrap().word,
            alt.words.first().unwrap().start,
            alt.words.first().unwrap().end,
            alt.words.last().unwrap().word,
            alt.words.last().unwrap().start,
            alt.words.last().unwrap().end,
        );
    }
    Ok(())
}

async fn run_batch_tests(
    base_url: &str,
    api_key: &str,
    model: &str,
    mono_path: &Path,
    mono_duration_s: f64,
    stereo_path: &Path,
    stereo_duration_s: f64,
) -> Result<()> {
    println!("\n=== TEST 1: BATCH (mono + 2-channel) ===");

    // Mono
    let mono_lang: Vec<Language> = vec![ISO639::En.into()];
    let mono_adapter = AdapterKind::from_url_and_languages(base_url, &mono_lang, Some(model));
    ensure!(
        mono_adapter == AdapterKind::Deepgram,
        "expected Deepgram adapter for custom base_url, got {mono_adapter:?}"
    );
    let mono_params = build_batch_listen_params(model, 1, SAMPLE_RATE, mono_lang);
    let mono_client = BatchClient::<DeepgramAdapter>::builder()
        .api_base(base_url.to_string())
        .api_key(api_key.to_string())
        .params(mono_params)
        .build();
    let t0 = Instant::now();
    let mono_resp = mono_client
        .transcribe_file(mono_path)
        .await
        .context("mono batch transcribe_file failed")?;
    println!("  [batch:mono] completed in {:.2?}", t0.elapsed());
    validate_batch_response("mono", &mono_resp, 1, mono_duration_s)?;

    // Stereo
    let stereo_langs: Vec<Language> = vec![ISO639::En.into(), ISO639::Fr.into()];
    let stereo_adapter = AdapterKind::from_url_and_languages(base_url, &stereo_langs, Some(model));
    ensure!(
        stereo_adapter == AdapterKind::Deepgram,
        "expected Deepgram adapter for custom base_url, got {stereo_adapter:?}"
    );
    let stereo_params = build_batch_listen_params(model, 2, SAMPLE_RATE, stereo_langs);
    let stereo_client = BatchClient::<DeepgramAdapter>::builder()
        .api_base(base_url.to_string())
        .api_key(api_key.to_string())
        .params(stereo_params)
        .build();
    let t1 = Instant::now();
    let stereo_resp = stereo_client
        .transcribe_file(stereo_path)
        .await
        .context("stereo batch transcribe_file failed")?;
    println!("  [batch:stereo] completed in {:.2?}", t1.elapsed());
    validate_batch_response("stereo", &stereo_resp, 2, stereo_duration_s)?;

    Ok(())
}

async fn run_live_test(
    base_url: &str,
    api_key: &str,
    model: &str,
    mic_samples: &[i16],
    spk_samples: &[i16],
    duration_secs: usize,
) -> Result<()> {
    let total_samples = duration_secs * SAMPLE_RATE as usize;
    let mic = tile_samples(mic_samples, total_samples);
    let spk = tile_samples(spk_samples, total_samples);
    let languages: Vec<Language> = vec![ISO639::En.into(), ISO639::Fr.into()];

    let adapter_kind = AdapterKind::from_url_and_languages(base_url, &languages, Some(model));
    ensure!(
        adapter_kind == AdapterKind::Deepgram,
        "expected Deepgram adapter for custom base_url, got {adapter_kind:?}"
    );
    let adapter = DeepgramAdapter::default();
    ensure!(
        adapter.supports_native_multichannel(),
        "DeepgramAdapter must support native multichannel"
    );

    let listen_params = build_live_listen_params(model, languages);
    let ws_url = adapter.build_ws_url(
        &owhisper_client::append_provider_param(base_url, adapter.provider_name()),
        &listen_params,
        2,
    );
    let auth_header = adapter.build_auth_header(Some(api_key));
    println!("\n=== TEST 2 & 3: LIVE (2-ch native multichannel, {duration_secs}s, default 20s slices) ===");
    println!("  WS URL: {ws_url}");
    println!(
        "  Auth header: {:?}",
        auth_header.as_ref().map(|(k, v)| (*k, format!("{}...", &v[..v.len().min(10)])))
    );

    // Exact construction from crates/listener-core/src/actors/listener/adapters.rs:620-635
    let client = ListenClient::builder()
        .adapter::<DeepgramAdapter>()
        .api_base(base_url.to_string())
        .api_key(api_key.to_string())
        .params(listen_params)
        .connect_policy(desktop_connect_policy())
        .extra_header("x-device-fingerprint", anlg_host::fingerprint())
        .build_dual()
        .await
        .context("ListenClient::build_dual failed")?;

    let (tx, rx) = tokio::sync::mpsc::channel::<ListenClientDualInput>(32);
    let outbound = tokio_stream::wrappers::ReceiverStream::new(rx);
    let (listen_stream, handle) = client
        .from_realtime_audio(outbound)
        .await
        .context("from_realtime_audio failed")?;
    ensure!(
        handle.expected_finalize_count() == 1,
        "expected DualHandle::Native expected_finalize_count == 1, got {}",
        handle.expected_finalize_count()
    );

    futures_util::pin_mut!(listen_stream);

    let mut progress = StreamProgress::new(Instant::now());
    let mut processor = TranscriptProcessor::new()
        .with_partial_finalization(true)
        .with_flush_partial_finalization(true)
        .with_final_word_stitching(true);

    let mut streaming_responses: Vec<StreamResponse> = Vec::new();
    let mut chunk_idx = 0usize;
    let total_chunks = total_samples / CHUNK_SAMPLES;
    let mut ticker = tokio::time::interval(Duration::from_millis(CHUNK_MS));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    let stream_started = Instant::now();
    println!("  Streaming {total_chunks} x {CHUNK_MS}ms chunks ({duration_secs}s)...");

    loop {
        tokio::select! {
            _ = ticker.tick(), if chunk_idx < total_chunks => {
                let s0 = chunk_idx * CHUNK_SAMPLES;
                let s1 = s0 + CHUNK_SAMPLES;
                let mic_bytes = pcm16_to_le_bytes(&mic[s0..s1]);
                let spk_bytes = pcm16_to_le_bytes(&spk[s0..s1]);
                let active = active_audio_samples(&mic_bytes).max(active_audio_samples(&spk_bytes));
                if progress.observe_audio(active, Instant::now()) {
                    bail!(
                        "Watchdog triggered while streaming at chunk {chunk_idx}/{total_chunks} ({:.2}s): active_samples={}, unfinalized_samples={}, max_since_progress={:.2}s",
                        stream_started.elapsed().as_secs_f64(),
                        progress.active_samples,
                        progress.unfinalized_samples,
                        progress.max_secs_since_progress,
                    );
                }
                tx.send(MixedMessage::Audio((mic_bytes, spk_bytes)))
                    .await
                    .context("failed to send dual audio chunk")?;
                chunk_idx += 1;
                if chunk_idx == total_chunks {
                    println!(
                        "  Finished streaming {total_chunks} chunks in {:.2?}; invoking collect_final_responses...",
                        stream_started.elapsed()
                    );
                    break;
                }
            }
            item = tokio::time::timeout(LISTEN_STREAM_TIMEOUT, listen_stream.next()) => {
                match item {
                    Ok(Some(Ok(resp))) => {
                        let now = Instant::now();
                        progress.observe_response(now);
                        if let StreamResponse::ErrorResponse { error_code, error_message, provider } = &resp {
                            bail!("received ErrorResponse during streaming: provider={provider}, code={error_code:?}, msg={error_message}");
                        }
                        if let Some(delta) = processor.process(&resp) {
                            progress.observe_delta(&delta, now);
                        }
                        if let StreamResponse::TranscriptResponse { start, duration, from_finalize, channel_index, channel, .. } = &resp {
                            let ch = channel_index.first().copied().unwrap_or(-1);
                            let txt = channel.alternatives.first().map(|a| a.transcript.as_str()).unwrap_or("");
                            println!(
                                "  [stream @{:.2}s] ch={ch} start={start:.2}s dur={duration:.2}s from_finalize={from_finalize} words={} text={:?}",
                                stream_started.elapsed().as_secs_f64(),
                                channel.alternatives.first().map(|a| a.words.len()).unwrap_or(0),
                                txt
                            );
                        }
                        streaming_responses.push(resp);
                    }
                    Ok(Some(Err(err))) => bail!("WebSocket stream error during streaming: {err:?}"),
                    Ok(None) => bail!("WebSocket stream ended unexpectedly while audio was still streaming"),
                    Err(_) => bail!("LISTEN_STREAM_TIMEOUT (15m) elapsed while streaming"),
                }
            }
        }
    }

    let extra = Extra::default();
    let finalize_started = Instant::now();
    let (final_responses, stop_reason, finalize_timed_out) =
        collect_final_responses(listen_stream.as_mut(), &handle, 0.0, &extra, None).await?;
    println!(
        "  collect_final_responses finished in {:.2?}: reason={stop_reason:?}, finalize_handle_timed_out={finalize_timed_out}, count={}",
        finalize_started.elapsed(),
        final_responses.len()
    );

    ensure!(!finalize_timed_out, "handle.finalize() timed out (>1s)");
    ensure!(
        matches!(stop_reason, CollectStopReason::FromFinalizeMarker),
        "expected CollectStopReason::FromFinalizeMarker, got {stop_reason:?}"
    );

    for resp in &final_responses {
        if let StreamResponse::TranscriptResponse {
            start,
            duration,
            from_finalize,
            channel_index,
            channel,
            ..
        } = resp
        {
            let ch = channel_index.first().copied().unwrap_or(-1);
            let txt = channel
                .alternatives
                .first()
                .map(|a| a.transcript.as_str())
                .unwrap_or("");
            println!(
                "  [final] ch={ch} start={start:.2}s dur={duration:.2}s from_finalize={from_finalize} words={} text={:?}",
                channel.alternatives.first().map(|a| a.words.len()).unwrap_or(0),
                txt
            );
        } else if let StreamResponse::ErrorResponse {
            error_code,
            error_message,
            provider,
        } = resp
        {
            bail!("ErrorResponse in finals: provider={provider}, code={error_code:?}, msg={error_message}");
        }
    }

    // Drop stream & tx to trigger OutputDropGuard and close WebSocket cleanly
    drop(tx);
    drop(listen_stream);

    // Assertions on collected finals before from_finalize marker
    ensure!(
        !final_responses.is_empty(),
        "collect_final_responses returned empty vec"
    );
    let marker_idx = final_responses
        .iter()
        .position(is_from_finalize)
        .context("no from_finalize=true marker in collected finals")?;
    ensure!(
        marker_idx == final_responses.len() - 1,
        "expected from_finalize=true marker to be the last final response (idx {marker_idx} vs len {})",
        final_responses.len()
    );

    let before_marker = &final_responses[..marker_idx];
    let mut final_end_by_ch: HashMap<i32, f64> = HashMap::new();
    for resp in before_marker {
        if let StreamResponse::TranscriptResponse {
            start,
            duration,
            from_finalize,
            channel_index,
            channel,
            ..
        } = resp
        {
            ensure!(!from_finalize, "unexpected from_finalize=true before marker");
            ensure!(
                channel_index.len() == 2 && channel_index[1] == 2,
                "expected channel_index [ch, 2], got {channel_index:?}"
            );
            let ch = channel_index[0];
            let alt = channel
                .alternatives
                .first()
                .context("missing alternative in final response")?;
            ensure!(
                !alt.transcript.trim().is_empty() && !alt.words.is_empty(),
                "final response for ch{ch} before marker had empty transcript/words"
            );
            let end = start + duration;
            final_end_by_ch
                .entry(ch)
                .and_modify(|e| *e = e.max(end))
                .or_insert(end);
        }
    }

    for ch in [0, 1] {
        let end = final_end_by_ch
            .get(&ch)
            .copied()
            .with_context(|| format!("ch{ch} missing from collected finals before from_finalize marker"))?;
        ensure!(
            (end - duration_secs as f64).abs() < 1e-3,
            "ch{ch} collected final ends at {end:.3}s, expected {duration_secs}.000s (last audio missing!)"
        );
    }

    // Assertions across all transcript slices (streaming + before_marker)
    let mut slices_by_ch: HashMap<i32, Vec<(f64, f64)>> = HashMap::new();
    for resp in streaming_responses.iter().chain(before_marker.iter()) {
        if let StreamResponse::TranscriptResponse {
            start,
            duration,
            from_finalize,
            channel_index,
            channel,
            ..
        } = resp
        {
            if *from_finalize {
                continue;
            }
            let ch = channel_index[0];
            let alt = &channel.alternatives[0];
            for w in &alt.words {
                ensure!(
                    w.start >= *start - 1e-3 && w.start <= w.end && w.end <= start + duration + 0.05,
                    "ch{ch} word {:?} out of slice bounds [{start:.3}, {:.3}]: ({:.3}, {:.3})",
                    w.word,
                    start + duration,
                    w.start,
                    w.end
                );
            }
            slices_by_ch.entry(ch).or_default().push((*start, *duration));
        }
    }

    for ch in [0, 1] {
        let slices = slices_by_ch
            .get(&ch)
            .with_context(|| format!("no transcript slices received for ch{ch}"))?;
        let mut expected_start = 0.0;
        for (i, (start, dur)) in slices.iter().enumerate() {
            ensure!(
                (*start - expected_start).abs() < 1e-3,
                "ch{ch} slice {i} discontinuity: start={start:.3}, expected={expected_start:.3}"
            );
            expected_start = start + dur;
        }
        ensure!(
            (expected_start - duration_secs as f64).abs() < 1e-3,
            "ch{ch} total covered duration={expected_start:.3}s, expected {duration_secs}.000s"
        );
        println!(
            "  [verify:live] ch{ch}: {} slices, continuous coverage 0.00s -> {expected_start:.2}s",
            slices.len()
        );
    }

    ensure!(
        progress.max_secs_since_progress < 30.0,
        "30s period passed without transcript progress: max={:.2}s",
        progress.max_secs_since_progress
    );
    println!(
        "  [verify:watchdog] max_secs_since_progress={:.2}s (< 30.0s threshold) — OK",
        progress.max_secs_since_progress
    );

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let args: Vec<String> = std::env::args().collect();
    let mut base_url = "http://127.0.0.1:18765/v1".to_string();
    // Optional real-speech fixtures (english-timing.wav, french-timing.wav), kept outside
    // the repo. Without them the harness synthesizes speech-like audio, which is enough
    // for the protocol checks with ANARLOG_NPU_ENGINE=fake.
    let mut fixtures_dir: Option<PathBuf> = std::env::var_os("ANARLOG_NPU_FIXTURES").map(PathBuf::from);
    let mut mode = "fake".to_string();
    let mut model = "nova-3".to_string();
    let mut live_secs = 45usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--base-url" => {
                base_url = args.get(i + 1).context("--base-url needs value")?.clone();
                i += 2;
            }
            "--fixtures-dir" => {
                fixtures_dir = Some(PathBuf::from(args.get(i + 1).context("--fixtures-dir needs value")?));
                i += 2;
            }
            "--mode" => {
                mode = args.get(i + 1).context("--mode needs value")?.clone();
                i += 2;
            }
            "--model" => {
                model = args.get(i + 1).context("--model needs value")?.clone();
                i += 2;
            }
            "--live-secs" => {
                live_secs = args.get(i + 1).context("--live-secs needs value")?.parse()?;
                i += 2;
            }
            other => bail!("unknown arg: {other}"),
        }
    }

    let api_key = "local-placeholder";
    let temp_dir = tempfile::tempdir()?;
    let (en_path, fr_path) = match &fixtures_dir {
        Some(dir) if dir.join("english-timing.wav").is_file() && dir.join("french-timing.wav").is_file() => {
            (dir.join("english-timing.wav"), dir.join("french-timing.wav"))
        }
        _ => {
            ensure!(
                mode == "fake",
                "mode={mode} needs real speech: set ANARLOG_NPU_FIXTURES or pass --fixtures-dir"
            );
            println!("No fixtures found; synthesizing speech-like audio (fake-engine protocol checks).");
            let en = temp_dir.path().join("synthetic-a.wav");
            let fr = temp_dir.path().join("synthetic-b.wav");
            write_wav(&en, 1, &synth_speech_like(8.0, 220.0))?;
            write_wav(&fr, 1, &synth_speech_like(9.5, 330.0))?;
            (en, fr)
        }
    };
    let en_samples = read_mono_pcm16_wav(&en_path)?;
    let en_dur = en_samples.len() as f64 / SAMPLE_RATE as f64;

    let stereo_path = temp_dir.path().join("stereo_en_fr.wav");

    if mode == "npu-smoke" {
        let stereo_dur = build_stereo_wav(&en_samples, &en_samples, &stereo_path)?;
        run_batch_tests(
            &base_url,
            api_key,
            &model,
            &en_path,
            en_dur,
            &stereo_path,
            stereo_dur,
        )
        .await?;
        run_live_test(&base_url, api_key, &model, &en_samples, &en_samples, live_secs).await?;
    } else {
        let fr_samples = read_mono_pcm16_wav(&fr_path)?;
        let stereo_dur = build_stereo_wav(&en_samples, &fr_samples, &stereo_path)?;
        run_batch_tests(
            &base_url,
            api_key,
            &model,
            &en_path,
            en_dur,
            &stereo_path,
            stereo_dur,
        )
        .await?;
        run_live_test(&base_url, api_key, &model, &en_samples, &fr_samples, live_secs).await?;
    }

    println!("\nALL HARNESS TESTS PASSED (mode={mode})");
    Ok(())
}
