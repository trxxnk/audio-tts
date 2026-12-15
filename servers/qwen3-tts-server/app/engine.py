"""Qwen3-TTS CustomVoice, Base clone and Voice Design. Weights load from disk or Hugging Face."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from tts_common.audio import encode_speech
from tts_common.lifecycle import QWEN_CLONE_ID, QWEN_CUSTOM_ID, WeightSlot

QWEN_DESIGN_ID = "qwen3-tts-design"
from tts_common.paths import models_dir
from tts_common.refs import materialize_reference

from app import config

log = logging.getLogger("qwen3-tts")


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
    """Trust the container env. Probing torch here would create a CUDA context."""
    explicit = os.getenv("QWEN_TTS_DEVICE", "").strip()
    runtime = os.getenv("RUNTIME", "").strip().lower()
    if explicit:
        return explicit
    if runtime == "cpu":
        return "cpu"
    if runtime == "cuda":
        return "cuda:0"
    return "cpu"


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
        self.device = ""
        self.dtype_name = ""
        self.attn = "sdpa"
        self.custom_source = ""
        self.clone_source = ""
        self.design_source = ""
        self.custom_slot = WeightSlot(QWEN_CUSTOM_ID, "", self._lock, self._load_custom_weights)
        self.clone_slot = WeightSlot(QWEN_CLONE_ID, "", self._lock, self._load_clone_weights)
        self.design_slot = WeightSlot(QWEN_DESIGN_ID, "", self._lock, self._load_design_weights)

    def prepare(self) -> None:
        self.device = resolve_device()
        self.dtype_name = resolve_dtype_name(self.device)
        self.attn = os.getenv("QWEN_TTS_ATTN", "sdpa").strip() or "sdpa"
        self.custom_source = _local_or_repo("QWEN_TTS_MODEL", "custom", config.CUSTOM_REPO)
        self.clone_source = _local_or_repo("QWEN_TTS_CLONE_MODEL", "base", config.CLONE_REPO)
        self.design_source = _local_or_repo("QWEN_TTS_DESIGN_MODEL", "voice-design", config.DESIGN_REPO)
        self.custom_slot.set_device(self.device)
        self.clone_slot.set_device(self.device)
        self.design_slot.set_device(self.device)

    def preload(self) -> None:
        """Startup only. Loads CustomVoice. Clone and Voice Design stay unloaded."""
        self.custom_slot.load_blocking(model_id=QWEN_CUSTOM_ID)

    def _load_custom_weights(self) -> Any:
        return self._from_pretrained(self.custom_source)

    def _load_clone_weights(self) -> Any:
        return self._from_pretrained(self.clone_source)

    def _load_design_weights(self) -> Any:
        return self._from_pretrained(self.design_source)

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
        model_id: str,
        voice: str | None,
        language: str | None,
        instructions: str | None,
        instruct: str | None,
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
        if model_id == QWEN_CUSTOM_ID:
            if refs:
                raise ValueError("qwen3-tts-custom does not accept input_references")
            if not voice:
                raise ValueError("voice is required")
            self.custom_slot.raise_if_not_loaded()
            wav, sample_rate = self._custom_voice(text, voice, lang, instructions or "")
        elif model_id == QWEN_CLONE_ID:
            if voice:
                raise ValueError("qwen3-tts-clone does not accept voice")
            if instructions:
                raise ValueError("qwen3-tts-clone does not accept instructions")
            if not refs:
                raise ValueError("input_references is required")
            self.clone_slot.raise_if_not_loaded()
            wav, sample_rate = self._clone(text, lang, refs[0])
        elif model_id == QWEN_DESIGN_ID:
            if voice:
                raise ValueError("qwen3-tts-design does not accept voice")
            if instructions:
                raise ValueError("qwen3-tts-design does not accept instructions")
            if refs:
                raise ValueError("qwen3-tts-design does not accept input_references")
            design = (instruct or "").strip()
            if not design:
                raise ValueError("instruct is required")
            self.design_slot.raise_if_not_loaded()
            wav, sample_rate = self._design(text, lang, design)
        else:
            raise ValueError(f"Model not found: {model_id}")
        payload, media, duration = encode_speech(wav, sample_rate, response_format or "wav", rate)
        return payload, media, sample_rate, duration

    def _custom_voice(self, text: str, voice: str, language: str, instructions: str):
        with self._lock:
            model = self.custom_slot.require()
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
            with self._lock:
                model = self.clone_slot.require()
                xvec_only = not ref_text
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

    def _design(self, text: str, language: str, instruct: str):
        with self._lock:
            model = self.design_slot.require()
            wavs, sample_rate = model.generate_voice_design(
                text=text.strip(),
                instruct=instruct,
                language=language,
                non_streaming_mode=True,
                do_sample=True,
            )
        return wavs[0], int(sample_rate)


engine = QwenEngine()
