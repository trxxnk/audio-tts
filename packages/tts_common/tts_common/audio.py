"""Encode synthesized waveforms to wav / mp3 / pcm, with optional atempo."""

from __future__ import annotations

import io
import shutil
import subprocess

import numpy as np
import soundfile as sf

MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "pcm": "audio/pcm",
}


def as_mono_float(wav: np.ndarray) -> np.ndarray:
    audio = np.asarray(wav, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    return np.ascontiguousarray(audio)


def atempo_filter(speed: float) -> str:
    """ffmpeg atempo chain. Each stage stays inside [0.5, 2.0]."""
    if speed <= 0:
        raise ValueError("speed must be > 0")
    parts: list[str] = []
    remaining = float(speed)
    while remaining > 2.0 + 1e-6:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5 - 1e-6:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.5f}")
    return ",".join(parts)


def wav_bytes(wav: np.ndarray, sample_rate: int) -> bytes:
    audio = np.clip(as_mono_float(wav), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, audio, int(sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _ffmpeg(wav_payload: bytes, speed: float, fmt: str) -> bytes:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is required for mp3, pcm, or speed != 1 and was not found on PATH")
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-i", "pipe:0"]
    if abs(speed - 1.0) >= 1e-3:
        cmd += ["-filter:a", atempo_filter(speed)]
    if fmt == "wav":
        cmd += ["-f", "wav", "pipe:1"]
    elif fmt == "mp3":
        cmd += ["-f", "mp3", "-codec:a", "libmp3lame", "-q:a", "2", "pipe:1"]
    elif fmt == "pcm":
        cmd += ["-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"]
    else:
        raise ValueError(f"unsupported response_format: {fmt}")
    proc = subprocess.run(cmd, input=wav_payload, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err}")
    return proc.stdout


def encode_speech(
    wav: np.ndarray,
    sample_rate: int,
    fmt: str,
    speed: float = 1.0,
) -> tuple[bytes, str, float]:
    """Return (bytes, media_type, duration_sec) for the delivered audio."""
    fmt = (fmt or "wav").lower()
    if fmt not in MEDIA_TYPES:
        raise ValueError(f"unsupported response_format: {fmt}")
    if speed <= 0:
        raise ValueError("speed must be > 0")
    audio = as_mono_float(wav)
    duration = float(audio.shape[0]) / float(sample_rate) / float(speed)
    payload = wav_bytes(audio, sample_rate)
    needs_ffmpeg = fmt != "wav" or abs(speed - 1.0) >= 1e-3
    if needs_ffmpeg:
        payload = _ffmpeg(payload, speed, fmt)
    elif fmt == "pcm":
        payload = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return payload, MEDIA_TYPES[fmt], duration
