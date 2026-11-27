"""Decode uploaded audio to interleaved 16 kHz little-endian PCM16."""

import io
import os
from pathlib import Path
import shutil
import subprocess
from dataclasses import dataclass
from tempfile import TemporaryDirectory
import wave


SAMPLE_RATE = 16_000
SAMPLE_BYTES = 2
PCM_MEDIA_TYPES = {"audio/pcm", "audio/linear16", "audio/l16", "audio/raw"}
RAW_MEDIA_TYPES = PCM_MEDIA_TYPES | {"", "application/octet-stream"}
FILE_DEMUXERS = "aac,aiff,amr,avi,caf,flac,matroska,mov,mp3,ogg,wav"


class InvalidAudio(ValueError):
    pass


class DecoderUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class PcmAudio:
    data: bytes
    channels: int

    @property
    def frames(self) -> int:
        return len(self.data) // (self.channels * SAMPLE_BYTES)

    def mono_chunk(self, channel: int, start: int, stop: int) -> bytes:
        stride = self.channels * SAMPLE_BYTES
        block = memoryview(self.data)[start * stride : stop * stride]
        if self.channels == 1:
            return bytes(block)

        offset = channel * SAMPLE_BYTES
        mono = bytearray(len(block) // self.channels)
        mono[::2] = block[offset::stride].tobytes()
        mono[1::2] = block[offset + 1 :: stride].tobytes()
        return bytes(mono)


def _read_pcm_wav(source, multichannel: bool) -> PcmAudio | None:
    try:
        with wave.open(source, "rb") as wav:
            channels = wav.getnchannels()
            if wav.getsampwidth() != SAMPLE_BYTES or wav.getframerate() != SAMPLE_RATE:
                return None
            if channels > 1 and not multichannel:
                return None
            frames = wav.getnframes()
            data = wav.readframes(frames)
            if not data or len(data) != frames * channels * SAMPLE_BYTES:
                raise InvalidAudio("WAV has empty or incomplete audio frames")
            return PcmAudio(data, channels)
    except (wave.Error, EOFError):
        return None


def _ffmpeg_executable() -> str:
    """ANARLOG_NPU_FFMPEG, else ffmpeg on PATH, else the binary bundled by imageio-ffmpeg.

    anarlog uploads recordings as MP3, and a stock Windows install has no ffmpeg, so the
    bundled binary keeps after-recording transcription working without system installs.
    """
    if configured := os.environ.get("ANARLOG_NPU_FFMPEG"):
        return configured
    if found := shutil.which("ffmpeg"):
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _decode_with_ffmpeg(
    body: bytes, multichannel: bool, raw_format: tuple[int, int] | None
) -> PcmAudio:
    # A seekable input also supports MP4/M4A files with metadata after the audio.
    with TemporaryDirectory(prefix="anarlog-audio-") as temp:
        source = Path(temp) / "input"
        output = Path(temp) / "decoded.wav"
        if raw_format is None:
            source.write_bytes(body)
        else:
            channels, sample_rate = raw_format
            with wave.open(str(source), "wb") as wav:
                wav.setparams((channels, SAMPLE_BYTES, sample_rate, 0, "NONE", ""))
                wav.writeframes(body)

        command = [
            _ffmpeg_executable(),
            "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
            "-protocol_whitelist", "file", "-format_whitelist", FILE_DEMUXERS,
            "-i", str(source), "-map", "0:a:0", "-map_metadata", "-1",
            "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
        ]
        if not multichannel:
            command.extend(["-ac", "1"])
        command.append(str(output))
        try:
            # No console window flash when the shim runs hidden under pythonw.
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            process = subprocess.run(command, capture_output=True, check=False, creationflags=flags)
        except OSError as error:
            raise DecoderUnavailable("FFmpeg is required to decode or resample this audio") from error

        if process.returncode != 0:
            raise InvalidAudio("FFmpeg could not decode the audio")
        audio = _read_pcm_wav(str(output), multichannel)
        if audio is None:
            raise InvalidAudio("FFmpeg did not produce PCM16 audio")
        return audio


def decode_audio(
    body: bytes,
    *,
    content_type: str,
    encoding: str | None,
    channels: int,
    sample_rate: int,
    multichannel: bool,
) -> PcmAudio:
    if not body:
        raise InvalidAudio("Audio body is empty")

    media_type = content_type.partition(";")[0].strip().lower()
    wav_header = body[:4] in (b"RIFF", b"RF64", b"RIFX") and body[8:12] == b"WAVE"
    if wav_header:
        audio = _read_pcm_wav(io.BytesIO(body), multichannel)
        if audio is not None:
            return audio

    if not wav_header and media_type in RAW_MEDIA_TYPES:
        if encoding is not None and encoding.lower() == "linear16":
            if len(body) % (channels * SAMPLE_BYTES):
                raise InvalidAudio("linear16 body does not contain complete sample frames")
            if sample_rate == SAMPLE_RATE and (multichannel or channels == 1):
                return PcmAudio(body, channels)
            return _decode_with_ffmpeg(body, multichannel, (channels, sample_rate))
        if media_type in PCM_MEDIA_TYPES:
            raise InvalidAudio("Raw PCM requires encoding=linear16")

    return _decode_with_ffmpeg(body, multichannel, None)
