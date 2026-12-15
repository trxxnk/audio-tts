from __future__ import annotations

import os

from dotenv import load_dotenv

from tts_common.lifecycle import QWEN_MODEL_ID
from tts_common.paths import ensure_dir, models_dir, repo_root

load_dotenv(repo_root() / ".env")


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


HOST = env("HOST", "0.0.0.0")
PORT = int(env("QWEN_TTS_PORT", "9510") or "9510")
MODEL_ID = QWEN_MODEL_ID
CUSTOM_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
CLONE_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DESIGN_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

ensure_dir(models_dir("qwen3"))
os.environ.setdefault("HF_HOME", str(models_dir("qwen3")))
os.environ.setdefault("HF_HUB_CACHE", str(models_dir("qwen3", "hub")))

DEFAULT_LANGUAGE = env("QWEN_TTS_LANGUAGE", "Russian") or "Russian"
PRELOAD = env("QWEN_TTS_PRELOAD", "true").lower() not in ("0", "false", "no", "off")
KEEP_BOTH = env("QWEN_TTS_KEEP_BOTH", "false").lower() in ("1", "true", "yes", "on")
MAX_INPUT_CHARS = int(env("TTS_MAX_INPUT_CHARS", "8000") or "8000")
