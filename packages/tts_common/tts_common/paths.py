from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """audio-tts/ — packages/tts_common/tts_common/paths.py → parents[3]."""
    return Path(__file__).resolve().parents[3]


def models_dir(*parts: str) -> Path:
    """Default weights root: <repo>/models[/parts...]."""
    base = Path(os.getenv("AUDIO_TTS_MODELS_ROOT", "").strip() or (repo_root() / "models"))
    return base.joinpath(*parts) if parts else base


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
