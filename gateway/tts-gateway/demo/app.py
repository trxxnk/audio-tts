"""Minimal Gradio demo for tts-gateway (HF Spaces style).

Talks only to the gateway HTTP API — no direct model ports.
"""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path

import gradio as gr
import httpx

GATEWAY_URL = os.getenv("TTS_GATEWAY_URL", "http://127.0.0.1:9500").rstrip("/")
DEMO_PORT = int(os.getenv("TTS_DEMO_PORT", "9520") or "9520")
TIMEOUT = float(os.getenv("TTS_DEMO_TIMEOUT", "900") or "900")

_FALLBACK_MODELS = ["qwen3-tts", "f5-tts"]
_FALLBACK_VOICES = [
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
_FALLBACK_LANGS = [
    "Russian",
    "Auto",
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Portuguese",
    "Spanish",
    "Italian",
]


def fetch_catalog() -> tuple[list[str], list[str], list[str]]:
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(f"{GATEWAY_URL}/v1/models")
            response.raise_for_status()
            data = response.json().get("data") or []
    except Exception:  # noqa: BLE001
        return list(_FALLBACK_MODELS), list(_FALLBACK_VOICES), list(_FALLBACK_LANGS)

    models = [item["id"] for item in data if isinstance(item, dict) and item.get("id")]
    voices: list[str] = []
    languages: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        for modality in item.get("output_modalities") or []:
            params = modality.get("supported_parameters") or {}
            voice = params.get("voice") or {}
            if voice.get("values"):
                voices = [str(v) for v in voice["values"]]
            lang = params.get("language") or {}
            if lang.get("values"):
                languages = [str(v) for v in lang["values"]]
    return models or list(_FALLBACK_MODELS), voices or list(_FALLBACK_VOICES), languages or list(_FALLBACK_LANGS)


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
    except Exception:  # noqa: BLE001
        return f"HTTP {response.status_code}: {response.text[:800]}"
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        param = err.get("param")
        suffix = f" ({param})" if param else ""
        return f"{err.get('code', 'error')}: {err.get('message', body)}{suffix}"
    return str(body)


def synthesize(
    text: str,
    model: str,
    voice: str,
    language: str,
    instructions: str,
    speed: float | None,
    ref_audio: str | None,
    ref_text: str,
) -> tuple[str | None, str]:
    spoken = (text or "").strip()
    if not spoken:
        return None, "Введите текст."

    payload: dict = {
        "model": model,
        "input": spoken,
        "response_format": "wav",
    }
    if speed is not None:
        payload["speed"] = float(speed)

    ref_path = Path(ref_audio) if ref_audio else None
    has_ref = ref_path is not None and ref_path.is_file()
    clone = model == "f5-tts" or has_ref

    if clone:
        if not has_ref or ref_path is None:
            return None, "Для клона нужен референс (для f5-tts он обязателен)."
        item: dict = {
            "type": "audio",
            "format": ref_path.suffix.lstrip(".").lower() or "wav",
            "data": base64.b64encode(ref_path.read_bytes()).decode("ascii"),
        }
        transcript = (ref_text or "").strip()
        if transcript:
            item["ref_text"] = transcript
        elif model == "f5-tts":
            return None, "Для f5-tts нужен ref_text — текст, который звучит в референсе."
        payload["input_references"] = [item]
        if model != "f5-tts" and language:
            payload["language"] = language
    else:
        if not voice:
            return None, "Выберите голос или приложите референс."
        payload["voice"] = voice
        if language:
            payload["language"] = language
        style = (instructions or "").strip()
        if style:
            payload["instructions"] = style

    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            response = client.post(f"{GATEWAY_URL}/v1/audio/speech", json=payload)
    except httpx.RequestError as exc:
        return None, f"Gateway недоступен ({GATEWAY_URL}): {exc}"

    if response.status_code >= 400:
        return None, _error_text(response)

    fd, name = tempfile.mkstemp(suffix=".wav", prefix="tts-demo-")
    os.close(fd)
    Path(name).write_bytes(response.content)
    duration = response.headers.get("x-duration-sec", "")
    sample_rate = response.headers.get("x-sample-rate", "")
    note = f"{model}"
    if duration:
        note += f" · {duration}s"
    if sample_rate:
        note += f" · {sample_rate} Hz"
    return name, note


MODELS, VOICES, LANGS = fetch_catalog()

with gr.Blocks(title="audio-tts demo") as demo:
    gr.Markdown(
        f"""
# audio-tts demo
Простой стенд к **tts-gateway** (`{GATEWAY_URL}`).
Текст → модель → Synthesize. Референс нужен для `f5-tts` и для клона Qwen3 (тогда голос не используется).
"""
    )
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(
                label="Text",
                lines=6,
                value="Привет. Это проверка локального синтеза речи.",
            )
            model = gr.Dropdown(choices=MODELS, value=MODELS[0], label="Model")
            voice = gr.Dropdown(choices=VOICES, value="dylan" if "dylan" in VOICES else VOICES[0], label="Voice")
            language = gr.Dropdown(choices=LANGS, value="Russian" if "Russian" in LANGS else LANGS[0], label="Language")
            instructions = gr.Textbox(label="Instructions", lines=2, placeholder="Calm male voiceover")
            speed = gr.Slider(minimum=0.25, maximum=4.0, value=1.0, step=0.05, label="Speed")
            ref_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Reference audio")
            ref_text = gr.Textbox(label="ref_text", lines=3)
            btn = gr.Button("Synthesize", variant="primary")
        with gr.Column():
            out_audio = gr.Audio(label="Speech", type="filepath")
            out_status = gr.Textbox(label="Status", lines=4)

    btn.click(
        fn=synthesize,
        inputs=[text, model, voice, language, instructions, speed, ref_audio, ref_text],
        outputs=[out_audio, out_status],
    )


if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=DEMO_PORT,
        share=False,
    )
