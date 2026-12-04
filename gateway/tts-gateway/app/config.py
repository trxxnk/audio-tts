from __future__ import annotations

import os

from dotenv import load_dotenv

from tts_common.paths import repo_root

load_dotenv(repo_root() / ".env")


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


HOST = env("HOST", "0.0.0.0")
PORT = int(env("GATEWAY_PORT", "9500") or "9500")
VERSION = "0.1.0"
STRICT = env("STRICT", "true").lower() not in ("0", "false", "no", "off")

QWEN_URL = env("QWEN_TTS_URL", "http://127.0.0.1:9510").rstrip("/")
F5_URL = env("F5_TTS_URL", "http://127.0.0.1:9511").rstrip("/")
HTTP_TIMEOUT = float(env("HTTP_TIMEOUT", "900") or "900")
MAX_INPUT_CHARS = int(env("TTS_MAX_INPUT_CHARS", "8000") or "8000")
