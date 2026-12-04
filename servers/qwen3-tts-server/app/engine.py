"""Qwen3-TTS CustomVoice + Base clone. Weights load from disk or Hugging Face."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from tts_common.audio import encode_speech
from tts_common.paths import models_dir
from tts_common.refs import materialize_reference

from app import config

log = logging.getLogger("qwen3-tts")


def _cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def _dtype(name: str):
    import torch

    table = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    key = name.lower().strip()
    if key not in table:
        raise ValueError(f"QWEN_TTS_DTYPE must be one of {', '.join(table)}, got {name!r}")
    return table[key]


def resolve_device() -> str:
    explicit = os.getenv("QWEN_TTS_DEVICE", "").strip()
    runtime = os.getenv("RUNTIME", "").strip().lower()
    if explicit:
        if explicit.startswith("cuda") and not _cuda_available():
            raise RuntimeError(f"QWEN_TTS_DEVICE={explicit} but CUDA is not available")
        return explicit
    if runtime == "cpu":
        return "cpu"
    if runtime == "cuda":
        if not _cuda_available():
            raise RuntimeError("RUNTIME=cuda but CUDA is not available")
        return "cuda:0"
    return "cuda:0" if _cuda_available() else "cpu"


def resolve_dtype_name(device: str) -> str:
    explicit = os.getenv("QWEN_TTS_DTYPE", "").strip()
    if explicit:
        return explicit
    return "float32" if device == "cpu" else "bfloat16"


def _is_filesystem_path(value: str) -> bool:
    if value.startswith(("Qwen/", "qwen/")):
        return False
    return "/" in value or "\\" in value or (len(value) > 2 and value[1] == ":")


def _local_or_repo(env_name: str, folder: str, repo_id: str) -> str:
    explicit = os.getenv(env_name, "").strip()
    if explicit:
        if _is_filesystem_path(explicit):
            path = Path(explicit)
            if not (path / "config.json").is_file():
                raise FileNotFoundError(f"{env_name} does not contain config.json: {explicit}")
            return str(path)
        return explicit
    local = models_dir("qwen3", folder)
    if (local / "config.json").is_file():
        return str(local)
    return repo_id


class QwenEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._custom: Any = None
        self._clone: Any = None
        self.device = ""
        self.dtype_name = ""
        self.attn = "sdpa"
        self.custom_source = ""
        self.clone_source = ""

    def prepare(self) -> None:
        self.device = resolve_device()
        self.dtype_name = resolve_dtype_name(self.device)
        self.attn = os.getenv("QWEN_TTS_ATTN", "sdpa").strip() or "sdpa"
        self.custom_source = _local_or_repo("QWEN_TTS_MODEL", "custom", config.CUSTOM_REPO)
        self.clone_source = _local_or_repo("QWEN_TTS_CLONE_MODEL", "base", config.CLONE_REPO)

    def load_custom(self) -> Any:
        self.prepare()
        with self._lock:
            if self._custom is not None:
                return self._custom
            if self._clone is not None and not config.KEEP_BOTH:
                self._clone = None
                self._empty_cache()
            self._custom = self._from_pretrained(self.custom_source)
            return self._custom

    def load_clone(self) -> Any:
        self.prepare()
        with self._lock:
            if self._clone is not None:
                return self._clone
            if self._custom is not None and not config.KEEP_BOTH:
                self._custom = None
                self._empty_cache()
            self._clone = self._from_pretrained(self.clone_source)
            return self._clone

    def _empty_cache(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _from_pretrained(self, source: str) -> Any:
        from qwen_tts import Qwen3TTSModel

        dtype = _dtype(self.dtype_name)
        kwargs = {"device_map": self.device, "dtype": dtype}
        log.info("loading Qwen3-TTS from %s device=%s dtype=%s attn=%s", source, self.device, self.dtype_name, self.attn)
        try:
            return Qwen3TTSModel.from_pretrained(source, attn_implementation=self.attn, **kwargs)
        except Exception:
            if self.attn == "sdpa":
                raise
            log.warning("attn %s failed, retrying with sdpa", self.attn)
            return Qwen3TTSModel.from_pretrained(source, attn_implementation="sdpa", **kwargs)

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None,
        language: str | None,
        instructions: str | None,
        speed: float | None,
        response_format: str,
        references: list[dict] | None,
    ) -> tuple[bytes, str, int, float]:
        if not text.strip():
            raise ValueError("input is empty")
        if len(text) > config.MAX_INPUT_CHARS:
            raise ValueError(f"input exceeds {config.MAX_INPUT_CHARS} characters")
        lang = language or config.DEFAULT_LANGUAGE
        rate = 1.0 if speed is None else float(speed)
        if references is not None and not isinstance(references, list):
            raise ValueError("input_references must be an array")
        refs = references or []
        if refs:
            if voice:
                raise ValueError("voice cannot be combined with input_references")
            wav, sample_rate = self._clone(text, lang, refs[0])
        else:
            if not voice:
                raise ValueError("voice is required when input_references is omitted")
            wav, sample_rate = self._custom_voice(text, voice, lang, instructions or "")
        payload, media, duration = encode_speech(wav, sample_rate, response_format or "wav", rate)
        return payload, media, sample_rate, duration

    def _custom_voice(self, text: str, voice: str, language: str, instructions: str):
        model = self.load_custom()
        with self._lock:
            wavs, sample_rate = model.generate_custom_voice(
                text=text.strip(),
                language=language,
                speaker=voice,
                instruct=instructions.strip(),
                non_streaming_mode=True,
                do_sample=True,
            )
        return wavs[0], int(sample_rate)

    def _clone(self, text: str, language: str, ref: dict):
        path, ref_text = materialize_reference(ref)
        try:
            model = self.load_clone()
            xvec_only = not ref_text
            with self._lock:
                wavs, sample_rate = model.generate_voice_clone(
                    text=text.strip(),
                    language=language,
                    ref_audio=str(path),
                    ref_text=ref_text,
                    x_vector_only_mode=xvec_only,
                    non_streaming_mode=True,
                    do_sample=True,
                )
            return wavs[0], int(sample_rate)
        finally:
            path.unlink(missing_ok=True)


engine = QwenEngine()
