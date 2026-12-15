"""Turn a gateway catalog item into the fields the demo may show.

The Gradio page reads ``GET /v1/models``. This module does not import Gradio,
so the same rules can be checked without starting the UI.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str
    note: str
    values: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    required: bool = False
    backend: bool = False


@dataclass(frozen=True)
class ModelForm:
    model_id: str
    fields: tuple[FieldSpec, ...]

    def field(self, name: str) -> FieldSpec | None:
        for item in self.fields:
            if item.name == name:
                return item
        return None


BACKEND_NOTE = "* обработка бэкенда, не параметр модели"

# Applied after the model returns audio. The catalog does not say this.
_BACKEND_FIELDS = {
    "qwen3-tts-custom": frozenset({"speed", "response_format"}),
    "qwen3-tts-clone": frozenset({"speed", "response_format"}),
    "qwen3-tts-design": frozenset({"speed", "response_format"}),
    "f5-tts": frozenset({"response_format"}),
}


def _field(model_id: str, name: str, kind: str, note: str, **kwargs) -> FieldSpec:
    backend = name in _BACKEND_FIELDS.get(model_id, frozenset())
    if backend:
        note = BACKEND_NOTE
    return FieldSpec(name, kind, note, backend=backend, **kwargs)


def _num(value: float) -> str:
    return f"{value:g}"


def _speech_params(item: dict) -> dict:
    for modality in item.get("output_modalities") or []:
        if isinstance(modality, dict) and modality.get("type") == "speech":
            params = modality.get("supported_parameters") or {}
            return params if isinstance(params, dict) else {}
    return {}


def _audio_inputs(item: dict) -> dict | None:
    for modality in item.get("input_modalities") or []:
        if isinstance(modality, dict) and modality.get("type") == "audio":
            inputs = modality.get("supported_inputs") or {}
            return inputs if isinstance(inputs, dict) else {}
    return None


def form_from_model(item: dict) -> ModelForm | None:
    model_id = item.get("id")
    if not isinstance(model_id, str) or not model_id:
        return None
    params = _speech_params(item)
    fields: list[FieldSpec] = []

    voice = params.get("voice") if isinstance(params.get("voice"), dict) else None
    if voice and voice.get("values"):
        values = tuple(str(value) for value in voice["values"])
        excluded = voice.get("references") == "excluded"
        note = "обязателен без референса; вместе с референсом нельзя" if excluded else "голос"
        fields.append(FieldSpec("voice", "enum", note, values=values, required=not excluded))

    language = params.get("language") if isinstance(params.get("language"), dict) else None
    if language and language.get("values"):
        values = tuple(str(value) for value in language["values"])
        fields.append(FieldSpec("language", "enum", "язык синтеза", values=values))

    if "instructions" in params:
        note = "строка, только вместе с voice"
        if voice and voice.get("references") == "excluded":
            note = "строка, только вместе с voice, не с референсом"
        fields.append(FieldSpec("instructions", "string", note))

    if "instruct" in params:
        spec = params.get("instruct") if isinstance(params.get("instruct"), dict) else {}
        fields.append(
            FieldSpec("instruct", "string", "описание голоса", required=bool(spec.get("required")))
        )

    speed = params.get("speed") if isinstance(params.get("speed"), dict) else None
    if speed and "min" in speed and "max" in speed:
        lo = float(speed["min"])
        hi = float(speed["max"])
        fields.append(_field(model_id, "speed", "range", "", minimum=lo, maximum=hi))

    formats = params.get("response_format") if isinstance(params.get("response_format"), dict) else None
    if formats and formats.get("values"):
        values = tuple(str(value) for value in formats["values"])
        fields.append(_field(model_id, "response_format", "enum", "формат ответа", values=values))

    audio = _audio_inputs(item)
    if audio is not None:
        has_voice = voice is not None
        required = not has_voice
        note = "один клип, обязателен" if required else "один клип, необязателен; заменяет voice"
        fields.append(FieldSpec("input_references", "audio", note, required=required))
        ref_text = audio.get("ref_text")
        if ref_text in ("required", "optional"):
            required_text = ref_text == "required"
            text_note = "текст, который звучит в референсе" if required_text else "необязателен; без него клон идёт в x-vector"
            fields.append(FieldSpec("ref_text", "string", text_note, required=required_text))

    return ModelForm(model_id, tuple(fields))


def forms_from_catalog(data: list) -> dict[str, ModelForm]:
    forms: dict[str, ModelForm] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        form = form_from_model(item)
        if form is not None:
            forms[form.model_id] = form
    return forms


def _marked(field: FieldSpec) -> str:
    return f"{field.name}*" if field.backend else field.name


STATE_WORDS = {
    "loading": "загружается",
    "unloading": "выгружается",
    "loaded": "загружена",
    "unloaded": "не загружена",
    "error": "ошибка",
}


def catalog_state(item: dict) -> str:
    status = item.get("status") if isinstance(item, dict) else None
    if not isinstance(status, dict):
        return "unloaded"
    value = status.get("value")
    return str(value) if isinstance(value, str) and value else "unloaded"


def component_state(item: dict, component_id: str | None) -> str:
    if component_id:
        for comp in item.get("components") or []:
            if isinstance(comp, dict) and comp.get("id") == component_id:
                return catalog_state(comp)
        if component_id == item.get("id"):
            return catalog_state(item)
        return "unloaded"
    return catalog_state(item)


def is_resident(item: dict) -> bool:
    if catalog_state(item) == "loaded":
        return True
    for comp in item.get("components") or []:
        if isinstance(comp, dict) and catalog_state(comp) == "loaded":
            return True
    return False


def others_to_unload(items: list, target_id: str) -> list[str]:
    found: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or model_id == target_id:
            continue
        if is_resident(item):
            found.append(model_id)
    return found


def state_word(value: str) -> str:
    return STATE_WORDS.get(value, value)


F5_STRESS_NOTE = (
    "Поддерживает разметку ударений: знак + перед ударной гласной. "
    "Для качества рекомендуется ставить + перед всеми ударными гласными."
)


def render_parameters(form: ModelForm, state: str | None = None) -> str:
    title = f"**{form.model_id}**"
    if state:
        title += f" · {state_word(state)}"
    lines = [title]
    for field in form.fields:
        name = _marked(field)
        parts: list[str] = []
        if field.kind == "enum" and field.values:
            parts.append(", ".join(field.values))
        elif field.kind == "range" and field.minimum is not None and field.maximum is not None:
            parts.append(f"{_num(field.minimum)}–{_num(field.maximum)}")
        if field.note and not field.backend:
            parts.append(field.note)
        if parts:
            lines.append(f"- `{name}` — {'. '.join(parts)}")
        else:
            lines.append(f"- `{name}`")
    if form.model_id == "f5-tts":
        lines.append("")
        lines.append(F5_STRESS_NOTE)
    return "\n".join(lines)


def clamp_speed(form: ModelForm, value: float | None) -> float | None:
    field = form.field("speed")
    if field is None or field.minimum is None or field.maximum is None:
        return None
    try:
        current = 1.0 if value is None else float(value)
    except (TypeError, ValueError):
        current = 1.0
    return min(field.maximum, max(field.minimum, current))


def choose(current: str | None, choices: tuple[str, ...] | list[str], preferred: str | None = None) -> str | None:
    options = list(choices)
    if current in options:
        return current
    if preferred in options:
        return preferred
    return options[0] if options else None
