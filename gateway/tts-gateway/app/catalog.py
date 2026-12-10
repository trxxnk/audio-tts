from __future__ import annotations

from typing import Any
from urllib.parse import unquote

from tts_common.lifecycle import F5_MODEL_ID, QWEN_CLONE_ID, QWEN_CUSTOM_ID, QWEN_MODEL_ID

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


MODELS: list[dict[str, Any]] = [
    {
        "id": QWEN_MODEL_ID,
        "object": "model",
        "owned_by": "qwen3-tts-server",
        "name": "Qwen3 TTS",
        "description": (
            "CustomVoice 1.7B preset speakers, optional style instructions. "
            "One reference clip switches the request to the Base clone model; "
            "voice and instructions are not combined with that clip."
        ),
        "backend": "qwen",
        "lifecycle": {
            "default_component": QWEN_CUSTOM_ID,
            "components": [QWEN_CUSTOM_ID, QWEN_CLONE_ID],
        },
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
                    "voice": {
                        "type": "enum",
                        "values": QWEN_VOICES,
                        "references": "excluded",
                    },
                    "language": {"type": "enum", "values": QWEN_LANGUAGES},
                    "instructions": {"type": "string"},
                    "speed": {"type": "range", "min": 0.25, "max": 4.0},
                    "response_format": {
                        "type": "enum",
                        "values": ["wav", "mp3", "pcm"],
                    },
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
