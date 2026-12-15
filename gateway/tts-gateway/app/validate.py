from __future__ import annotations

from typing import Any

from app import config
from app.catalog import audio_inputs, speech_params
from tts_common.errors import raise_api_error

_KNOWN_FIELDS = {
    "model",
    "input",
    "voice",
    "speed",
    "instructions",
    "instruct",
    "input_references",
    "response_format",
    "language",
}


def _enum_match(raw: str, values: list[str]) -> str | None:
    for value in values:
        if value.lower() == raw.lower():
            return value
    return None


def validate_speech(model: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    mid = model["id"]
    unknown = sorted(set(body) - _KNOWN_FIELDS)
    if unknown and config.STRICT:
        raise_api_error(
            400,
            f"Model {mid} does not support {unknown[0]}",
            code="unsupported_parameter",
            param=unknown[0],
        )

    if "input" not in body or not isinstance(body.get("input"), str) or not body["input"].strip():
        raise_api_error(400, "input is required", code="missing_parameter", param="input")
    text = body["input"].strip()
    if len(text) > config.MAX_INPUT_CHARS:
        raise_api_error(
            400,
            f"input exceeds {config.MAX_INPUT_CHARS} characters",
            code="invalid_parameter",
            param="input",
        )

    caps = speech_params(model)
    refs_spec = audio_inputs(model)
    raw_refs = body.get("input_references")
    if raw_refs is None:
        references: list[Any] = []
    elif isinstance(raw_refs, list):
        references = raw_refs
    else:
        raise_api_error(
            400,
            "input_references must be an array",
            code="invalid_parameter",
            param="input_references",
        )

    if references and refs_spec is None:
        raise_api_error(
            400,
            f"Model {mid} does not support input_references",
            code="unsupported_parameter",
            param="input_references",
        )

    limits = (refs_spec or {}).get("references") or {}
    ref_min = int(limits.get("min", 0))
    ref_max = int(limits.get("max", 1))
    voice_cap = caps.get("voice") or {}
    has_voice_cap = "voice" in caps
    clone_only = refs_spec is not None and not has_voice_cap

    if clone_only and len(references) < ref_min:
        raise_api_error(
            400,
            f"Model {mid} requires input_references",
            code="missing_parameter",
            param="input_references",
        )
    if references and (len(references) < ref_min or len(references) > ref_max):
        raise_api_error(
            400,
            f"Model {mid} accepts {ref_min}..{ref_max} reference audio clips",
            code="invalid_parameter",
            param="input_references",
        )

    cleaned_refs: list[dict[str, Any]] = []
    ref_policy = (refs_spec or {}).get("ref_text")
    for index, item in enumerate(references):
        param = f"input_references[{index}]"
        if not isinstance(item, dict):
            raise_api_error(400, "reference must be an object", code="invalid_parameter", param=param)
        if item.get("type") not in (None, "audio"):
            raise_api_error(400, "reference type must be audio", code="invalid_parameter", param=f"{param}.type")
        has_data = bool(item.get("data"))
        has_url = bool(item.get("url"))
        if has_data == has_url:
            raise_api_error(
                400,
                "reference requires exactly one of data or url",
                code="invalid_parameter",
                param=param,
            )
        ref_text = item.get("ref_text")
        text_value = ref_text.strip() if isinstance(ref_text, str) else ""
        if ref_policy == "required" and not text_value:
            raise_api_error(
                400,
                f"Model {mid} requires input_references with ref_text",
                code="missing_parameter",
                param=f"{param}.ref_text",
            )
        if ref_text is not None and not isinstance(ref_text, str):
            raise_api_error(400, "ref_text must be a string", code="invalid_parameter", param=f"{param}.ref_text")
        cleaned = {
            "type": "audio",
            "ref_text": text_value or None,
        }
        if has_data:
            if not isinstance(item["data"], str):
                raise_api_error(400, "reference data must be a base64 string", code="invalid_parameter", param=f"{param}.data")
            cleaned["data"] = item["data"]
        else:
            if not isinstance(item["url"], str):
                raise_api_error(400, "reference url must be a string", code="invalid_parameter", param=f"{param}.url")
            cleaned["url"] = item["url"].strip()
        if item.get("format") is not None:
            if not isinstance(item["format"], str):
                raise_api_error(400, "reference format must be a string", code="invalid_parameter", param=f"{param}.format")
            cleaned["format"] = item["format"]
        cleaned_refs.append(cleaned)

    voice_raw = body.get("voice")
    voice_present = isinstance(voice_raw, str) and bool(voice_raw.strip())
    if voice_raw is not None and not isinstance(voice_raw, str):
        raise_api_error(400, "voice must be a string", code="invalid_parameter", param="voice")
    if voice_present and "voice" not in caps:
        raise_api_error(
            400,
            f"Model {mid} does not support voice",
            code="unsupported_parameter",
            param="voice",
        )
    voice = None
    if voice_present:
        values = list(voice_cap.get("values") or [])
        voice = _enum_match(voice_raw.strip(), values) if voice_cap.get("type") == "enum" else voice_raw.strip()
        if voice_cap.get("type") == "enum" and voice is None:
            raise_api_error(
                400,
                f"Invalid voice for {mid}: {voice_raw}",
                code="invalid_parameter",
                param="voice",
            )
        if cleaned_refs and voice_cap.get("references") == "excluded":
            raise_api_error(
                400,
                f"Model {mid} does not allow voice together with input_references",
                code="invalid_parameter",
                param="voice",
            )
    elif has_voice_cap and not cleaned_refs:
        raise_api_error(
            400,
            f"Model {mid} requires voice when input_references is omitted",
            code="missing_parameter",
            param="voice",
        )

    instructions = body.get("instructions")
    instructions_present = isinstance(instructions, str) and bool(instructions.strip())
    if instructions is not None and not isinstance(instructions, str):
        raise_api_error(400, "instructions must be a string", code="invalid_parameter", param="instructions")
    if instructions_present and "instructions" not in caps:
        raise_api_error(
            400,
            f"Model {mid} does not support instructions",
            code="unsupported_parameter",
            param="instructions",
        )
    if instructions_present and cleaned_refs and voice_cap.get("references") == "excluded":
        raise_api_error(
            400,
            f"Model {mid} does not apply instructions together with input_references",
            code="unsupported_parameter",
            param="instructions",
        )

    instruct = body.get("instruct")
    instruct_present = isinstance(instruct, str) and bool(instruct.strip())
    if instruct is not None and not isinstance(instruct, str):
        raise_api_error(400, "instruct must be a string", code="invalid_parameter", param="instruct")
    instruct_cap = caps.get("instruct") if isinstance(caps.get("instruct"), dict) else {}
    if instruct_present and "instruct" not in caps:
        raise_api_error(
            400,
            f"Model {mid} does not support instruct",
            code="unsupported_parameter",
            param="instruct",
        )
    if instruct_cap.get("required") and not instruct_present:
        raise_api_error(
            400,
            f"Model {mid} requires instruct",
            code="missing_parameter",
            param="instruct",
        )

    speed = None
    if "speed" in body and body["speed"] is not None:
        if "speed" not in caps:
            raise_api_error(
                400,
                f"Model {mid} does not support speed",
                code="unsupported_parameter",
                param="speed",
            )
        try:
            speed = float(body["speed"])
        except (TypeError, ValueError):
            raise_api_error(400, "speed must be a number", code="invalid_parameter", param="speed")
        bounds = caps["speed"]
        lo = float(bounds.get("min", 0.25))
        hi = float(bounds.get("max", 4.0))
        if speed < lo or speed > hi:
            raise_api_error(
                400,
                f"speed out of range for {mid}: {lo}..{hi}",
                code="invalid_parameter",
                param="speed",
            )

    language = None
    if body.get("language") not in (None, ""):
        if "language" not in caps:
            raise_api_error(
                400,
                f"Model {mid} does not support language",
                code="unsupported_parameter",
                param="language",
            )
        if not isinstance(body["language"], str):
            raise_api_error(400, "language must be a string", code="invalid_parameter", param="language")
        language = _enum_match(body["language"].strip(), list(caps["language"].get("values") or []))
        if language is None:
            raise_api_error(
                400,
                f"Invalid language for {mid}: {body['language']}",
                code="invalid_parameter",
                param="language",
            )

    fmt_cap = caps.get("response_format") or {}
    allowed_fmt = list(fmt_cap.get("values") or ["wav"])
    fmt_raw = body.get("response_format") or allowed_fmt[0]
    if not isinstance(fmt_raw, str):
        raise_api_error(400, "response_format must be a string", code="invalid_parameter", param="response_format")
    fmt = _enum_match(fmt_raw.strip(), allowed_fmt)
    if fmt is None:
        raise_api_error(
            400,
            f"Invalid response_format for {mid}: {fmt_raw}",
            code="invalid_parameter",
            param="response_format",
        )

    payload: dict[str, Any] = {
        "model": mid,
        "input": text,
        "response_format": fmt,
    }
    if voice is not None:
        payload["voice"] = voice
    if instructions_present:
        payload["instructions"] = instructions.strip()
    if instruct_present:
        payload["instruct"] = instruct.strip()
    if speed is not None:
        payload["speed"] = speed
    if language is not None:
        payload["language"] = language
    if cleaned_refs:
        payload["input_references"] = cleaned_refs
    return payload
