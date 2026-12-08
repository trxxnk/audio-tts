from __future__ import annotations

import os

from dotenv import load_dotenv

from tts_common.lifecycle import F5_MODEL_ID
from tts_common.paths import ensure_dir, models_dir, repo_root

load_dotenv(repo_root() / ".env")


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


HOST = env("HOST", "0.0.0.0")
PORT = int(env("F5_TTS_PORT", "9511") or "9511")
MODEL_ID = F5_MODEL_ID
MODEL_NAME = env("F5_TTS_MODEL", "F5TTS_v1_Base") or "F5TTS_v1_Base"

ensure_dir(models_dir("f5"))
os.environ.setdefault("HF_HOME", str(models_dir("f5")))
os.environ.setdefault("HF_HUB_CACHE", str(models_dir("f5", "hub")))

PRELOAD = env("F5_TTS_PRELOAD", "true").lower() not in ("0", "false", "no", "off")
MAX_INPUT_CHARS = int(env("TTS_MAX_INPUT_CHARS", "8000") or "8000")
SEED = env("F5_TTS_SEED", "")
NFE_STEP = int(env("F5_TTS_NFE_STEP", "32") or "32")
CFG_STRENGTH = float(env("F5_TTS_CFG_STRENGTH", "2") or "2")
CHUNK_PAUSE = float(env("F5_TTS_CHUNK_PAUSE", "0.35") or "0.35")
VOLUME = float(env("F5_TTS_VOLUME", "1.0") or "1.0")
