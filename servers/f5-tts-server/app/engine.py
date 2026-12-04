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
from tts_common.paths import models_dir
from tts_common.refs import materialize_reference

from app import config

log = logging.getLogger("f5-tts")


def _cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def resolve_device() -> str:
    explicit = os.getenv("F5_TTS_DEVICE", "").strip()
    runtime = os.getenv("RUNTIME", "").strip().lower()
    if explicit:
        if explicit.startswith("cuda") and not _cuda_available():
            raise RuntimeError(f"F5_TTS_DEVICE={explicit} but CUDA is not available")
        return explicit
    if runtime == "cpu":
        return "cpu"
    if runtime == "cuda":
        if not _cuda_available():
            raise RuntimeError("RUNTIME=cuda but CUDA is not available")
        return "cuda"
    return "cuda" if _cuda_available() else "cpu"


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
        self._model: Any = None
        self.device = ""
        self.checkpoint = ""
        self.vocab = ""

    def prepare(self) -> None:
        self.device = resolve_device()
        self.checkpoint = resolve_checkpoint()
        self.vocab = resolve_vocab()

    def load(self) -> Any:
        self.prepare()
        with self._lock:
            if self._model is not None:
                return self._model
            from f5_tts.api import F5TTS

            log.info(
                "loading F5-TTS model=%s ckpt=%s vocab=%s device=%s",
                config.MODEL_NAME,
                self.checkpoint or "(huggingface download)",
                self.vocab or "(package default)",
                self.device,
            )
            self._model = F5TTS(
                model=config.MODEL_NAME,
                ckpt_file=self.checkpoint,
                vocab_file=self.vocab,
                device=self.device,
                hf_cache_dir=str(models_dir("f5", "hub")),
            )
            return self._model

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
        ref_path, ref_text = materialize_reference(refs[0])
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
        model = self.load()
        seed = int(config.SEED) if config.SEED else None
        pause = max(0.0, config.CHUNK_PAUSE)
        pieces: list[np.ndarray] = []
        sample_rate: int | None = None
        with self._lock:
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
