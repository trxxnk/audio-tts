"""Materialize contract input_references (base64 or http URL) to a temp audio file."""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path

import httpx

MAX_REF_BYTES = 25 * 1024 * 1024


def _suffix(raw: bytes, declared: str | None) -> str:
    if declared:
        ext = declared.lower().strip().lstrip(".")
        if ext not in {"wav", "mp3", "flac", "ogg", "m4a", "aac"}:
            raise ValueError(f"unsupported reference format: {declared}")
        return "." + ext
    if raw[:4] == b"RIFF":
        return ".wav"
    if raw[:4] == b"fLaC":
        return ".flac"
    if raw[:4] == b"OggS":
        return ".ogg"
    if raw[:3] == b"ID3" or (len(raw) > 1 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return ".mp3"
    return ".wav"


def decode_audio_b64(data: str) -> bytes:
    payload = data.strip()
    if payload.startswith("data:"):
        payload = payload.split(",", 1)[-1]
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("input_references data is not valid base64") from exc
    if not raw:
        raise ValueError("input_references data is empty")
    if len(raw) > MAX_REF_BYTES:
        raise ValueError("reference audio exceeds 25 MB")
    return raw


def fetch_audio_url(url: str, timeout: float = 60.0) -> bytes:
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("reference url must be http or https")
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            response = client.get(url)
            response.raise_for_status()
    except httpx.HTTPError as exc:
        raise ValueError(f"failed to fetch reference url: {exc}") from exc
    raw = response.content
    if not raw:
        raise ValueError("reference url returned an empty body")
    if len(raw) > MAX_REF_BYTES:
        raise ValueError("reference audio exceeds 25 MB")
    return raw


def write_temp_audio(raw: bytes, declared_format: str | None) -> Path:
    fd, name = tempfile.mkstemp(suffix=_suffix(raw, declared_format), prefix="tts-ref-")
    os.close(fd)
    path = Path(name)
    path.write_bytes(raw)
    return path


def materialize_reference(item: dict) -> tuple[Path, str | None]:
    """Return (temp_path, ref_text). Caller deletes the file."""
    data = item.get("data")
    url = item.get("url")
    if data and url:
        raise ValueError("reference must set data or url, not both")
    if data:
        raw = decode_audio_b64(str(data))
    elif url:
        raw = fetch_audio_url(str(url))
    else:
        raise ValueError("reference requires data or url")
    ref_text = item.get("ref_text")
    text = str(ref_text).strip() if ref_text is not None else None
    return write_temp_audio(raw, item.get("format") if isinstance(item.get("format"), str) else None), text
