from __future__ import annotations

from typing import Any
from urllib.parse import unquote

from tts_common.lifecycle import F5_MODEL_ID, QWEN_CLONE_ID, QWEN_CUSTOM_ID

QWEN_DESIGN_ID = "qwen3-tts-design"

# Preset ids match Qwen3-TTS-12Hz-1.7B-CustomVoice spk_id keys.
QWEN_VOICES = [
    "vivian",
    "serena",
    "uncle_fu",
    "dylan",
    "eric",
    "ryan",
    "aiden",
    "ono_anna",
    "sohee",
]

QWEN_LANGUAGES = [
    "Auto",
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
]

_HIDDEN = ("backend", "lifecycle")


_QWEN_SPEED = {"type": "range", "min": 0.25, "max": 4.0}
_QWEN_FORMAT = {"type": "enum", "values": ["wav", "mp3", "pcm"]}
_QWEN_LANGUAGE = {"type": "enum", "values": QWEN_LANGUAGES}


MODELS: list[dict[str, Any]] = [
    {
        "id": QWEN_CUSTOM_ID,
        "object": "model",
        "owned_by": "qwen3-tts-server",
        "name": "Qwen3 CustomVoice",
        "description": "Пресет-голоса CustomVoice 1.7B. Голос, язык и instructions. Референса нет.",
        "backend": "qwen",
        "input_modalities": [{"type": "text"}],
        "output_modalities": [
            {
                "type": "speech",
                "supported_parameters": {
                    "voice": {"type": "enum", "values": QWEN_VOICES},
                    "language": _QWEN_LANGUAGE,
                    "instructions": {"type": "string"},
                    "speed": _QWEN_SPEED,
                    "response_format": _QWEN_FORMAT,
                },
            }
        ],
    },
    {
        "id": QWEN_CLONE_ID,
        "object": "model",
        "owned_by": "qwen3-tts-server",
        "name": "Qwen3 Voice Clone",
        "description": "Клон Base 1.7B с одного референса. Текст референса необязателен.",
        "backend": "qwen",
        "input_modalities": [
            {"type": "text"},
            {
                "type": "audio",
                "supported_inputs": {
                    "references": {"min": 1, "max": 1},
                    "ref_text": "optional",
                },
            },
        ],
        "output_modalities": [
            {
                "type": "speech",
                "supported_parameters": {
                    "language": _QWEN_LANGUAGE,
                    "speed": _QWEN_SPEED,
                    "response_format": _QWEN_FORMAT,
                },
            }
        ],
    },
    {
        "id": QWEN_DESIGN_ID,
        "object": "model",
        "owned_by": "qwen3-tts-server",
        "name": "Qwen3 Voice Design",
        "description": "Голос по описанию, VoiceDesign 1.7B. Текст, язык и instruct. Референса и пресета голоса нет.",
        "backend": "qwen",
        "input_modalities": [{"type": "text"}],
        "output_modalities": [
            {
                "type": "speech",
                "supported_parameters": {
                    "language": _QWEN_LANGUAGE,
                    "instruct": {"type": "string", "required": True},
                    "speed": _QWEN_SPEED,
                    "response_format": _QWEN_FORMAT,
                },
            }
        ],
    },
    {
        "id": F5_MODEL_ID,
        "object": "model",
        "owned_by": "f5-tts-server",
        "name": "F5-TTS",
        "description": (
            "Клон с одного референса и его текста. "
            "Поддерживает разметку ударений: знак + перед ударной гласной. "
            "Для качества рекомендуется ставить + перед всеми ударными гласными."
        ),
        "backend": "f5",
        "input_modalities": [
            {"type": "text"},
            {
                "type": "audio",
                "supported_inputs": {
                    "references": {"min": 1, "max": 1},
                    "ref_text": "required",
                },
            },
        ],
        "output_modalities": [
            {
                "type": "speech",
                "supported_parameters": {
                    "response_format": {"type": "enum", "values": ["wav"]},
                    "speed": {"type": "range", "min": 0.5, "max": 2.0},
                },
            }
        ],
    },
]


def public_model(model: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in model.items() if k not in _HIDDEN}


def get_model(model_id: str) -> dict[str, Any] | None:
    mid = unquote(model_id or "").strip()
    for model in MODELS:
        if model["id"] == mid:
            return model
    return None


def speech_params(model: dict[str, Any]) -> dict[str, Any]:
    for modality in model.get("output_modalities") or []:
        if modality.get("type") == "speech":
            return dict(modality.get("supported_parameters") or {})
    return {}


def audio_inputs(model: dict[str, Any]) -> dict[str, Any] | None:
    for modality in model.get("input_modalities") or []:
        if modality.get("type") == "audio":
            return dict(modality.get("supported_inputs") or {})
    return None
