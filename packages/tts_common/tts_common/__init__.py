"""Shared helpers for audio-tts servers and the gateway."""

from tts_common.errors import api_error, raise_api_error
from tts_common.paths import ensure_dir, models_dir, repo_root

__all__ = [
    "api_error",
    "raise_api_error",
    "ensure_dir",
    "models_dir",
    "repo_root",
]
