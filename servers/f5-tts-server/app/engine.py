"""F5-TTS inference. Uses a local checkpoint when configured, otherwise downloads F5TTS_v1_Base."""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from tts_common.audio import wav_bytes
from tts_common.lifecycle import F5_MODEL_ID, WeightSlot
from tts_common.paths import models_dir
from tts_common.refs import materialize_reference

from app import config

log = logging.getLogger("f5-tts")


def resolve_device() -> str:
    """Trust the container env. Probing torch here would create a CUDA context."""
    explicit = os.getenv("F5_TTS_DEVICE", "").strip()
    runtime = os.getenv("RUNTIME", "").strip().lower()
    if explicit:
        return explicit
    if runtime == "cpu":
        return "cpu"
    if runtime == "cuda":
        return "cuda"
    return "cpu"


def resolve_checkpoint() -> str:
    explicit = os.getenv("F5_TTS_CKPT", "").strip()
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"F5_TTS_CKPT not found: {explicit}")
        return str(path)
    root = models_dir("f5")
    for name in ("model_last_inference.safetensors", "model.safetensors"):
        candidate = root / name
        if candidate.is_file():
            return str(candidate)
    safetensors = sorted(path for path in root.glob("*.safetensors") if path.is_file())
    if len(safetensors) == 1:
        return str(safetensors[0])
    return ""


def resolve_vocab() -> str:
    explicit = os.getenv("F5_TTS_VOCAB", "").strip()
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"F5_TTS_VOCAB not found: {explicit}")
        return str(path)
    candidate = models_dir("f5", "vocab.txt")
    if candidate.is_file():
        return str(candidate)
    return ""


def split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n+", text.strip())
    return [part.strip() for part in parts if part.strip()]


class F5Engine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = ""
        self.checkpoint = ""
        self.vocab = ""
        self.slot = WeightSlot(F5_MODEL_ID, "", self._lock, self._load_weights)

    def prepare(self) -> None:
        self.device = resolve_device()
        self.checkpoint = resolve_checkpoint()
        self.vocab = resolve_vocab()
        self.slot.set_device(self.device)

    def preload(self) -> None:
        self.slot.load_blocking(model_id=config.MODEL_ID)

    def _load_weights(self) -> Any:
        return self._build_model()

    def _build_model(self) -> Any:
        from f5_tts.api import F5TTS

        log.info(
            "loading F5-TTS model=%s ckpt=%s vocab=%s device=%s",
            config.MODEL_NAME,
            self.checkpoint or "(huggingface download)",
            self.vocab or "(package default)",
            self.device,
        )
        return F5TTS(
            model=config.MODEL_NAME,
            ckpt_file=self.checkpoint,
            vocab_file=self.vocab,
            device=self.device,
            hf_cache_dir=str(models_dir("f5", "hub")),
        )

    def synthesize(
        self,
        text: str,
        *,
        speed: float | None,
        response_format: str,
        references: list[dict] | None,
    ) -> tuple[bytes, str, int, float]:
        if not text.strip():
            raise ValueError("input is empty")
        if len(text) > config.MAX_INPUT_CHARS:
            raise ValueError(f"input exceeds {config.MAX_INPUT_CHARS} characters")
        fmt = (response_format or "wav").lower()
        if fmt != "wav":
            raise ValueError("f5-tts only supports response_format=wav")
        if references is not None and not isinstance(references, list):
            raise ValueError("input_references must be an array")
        refs = references or []
        if len(refs) != 1:
            raise ValueError("f5-tts requires exactly one input reference")
        ref = refs[0]
        if not isinstance(ref, dict):
            raise ValueError("input_references must be an array")
        ref_text_hint = ref.get("ref_text")
        if not isinstance(ref_text_hint, str) or not ref_text_hint.strip():
            raise ValueError("ref_text is required")
        self.slot.raise_if_not_loaded()
        ref_path, ref_text = materialize_reference(ref)
        if not ref_text:
            ref_path.unlink(missing_ok=True)
            raise ValueError("ref_text is required")
        try:
            wav, sample_rate = self._infer(text, ref_path, ref_text, 1.0 if speed is None else float(speed))
        finally:
            ref_path.unlink(missing_ok=True)
        if config.VOLUME != 1.0:
            wav = np.clip(wav * config.VOLUME, -1.0, 1.0)
        payload = wav_bytes(wav, sample_rate)
        duration = float(np.asarray(wav).shape[0]) / float(sample_rate)
        return payload, "audio/wav", sample_rate, duration

    def _infer(self, text: str, ref_path: Path, ref_text: str, speed: float):
        chunks = split_paragraphs(text)
        if not chunks:
            raise ValueError("input is empty")
        if speed <= 0:
            raise ValueError("speed must be > 0")
        seed = int(config.SEED) if config.SEED else None
        pause = max(0.0, config.CHUNK_PAUSE)
        pieces: list[np.ndarray] = []
        sample_rate: int | None = None
        with self._lock:
            model = self.slot.require()
            for index, chunk in enumerate(chunks):
                audio, sr, _spec = model.infer(
                    ref_file=str(ref_path),
                    ref_text=ref_text,
                    gen_text=chunk,
                    seed=seed,
                    speed=speed,
                    nfe_step=config.NFE_STEP,
                    cfg_strength=config.CFG_STRENGTH,
                    show_info=log.info,
                )
                piece = np.asarray(audio, dtype=np.float32)
                if sample_rate is None:
                    sample_rate = int(sr)
                pieces.append(piece)
                if index < len(chunks) - 1 and pause > 0:
                    pieces.append(np.zeros(int(sample_rate * pause), dtype=np.float32))
        return np.concatenate(pieces), int(sample_rate or 24000)


engine = F5Engine()
