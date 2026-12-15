# TTS Gateway API — Contract v0.1

Локальный OpenAI-совместимый text-to-speech gateway.  
Ориентиры: OpenAI Audio Speech, OpenRouter `/audio/speech`, AI Hub `/v1/audio/speech`.

**Scope v0.1:** текст → audio bytes; voice / speed / instructions / language / voice clone (ref audio).  
**Вне scope:** realtime duplex, multi-speaker dialogue turns, image/video refs, URL delivery.

Соседние репозитории развиваются вместе с этим: [`../../audio-stt`](../../audio-stt) (тот же каркас gateway + model servers) и [`../../ai-hub`](../../ai-hub) (продуктовый клиент). Общий приём — lifecycle, форма ошибок, health, capabilities, образы cpu/cuda — переносится в STT и фиксируется здесь и в [`../../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md`](../../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md). Хаб вызывает только то, что описано в этом контракте и отдаёт `tts-gateway` (`backend/app/adapters/tts.py`, страницы Речь и Монитор).

Base URL: `http://<host>:9500`  
Префикс: `/v1`.

Реализация: `gateway/tts-gateway` проксирует на `qwen3-tts-server` :9510 и `f5-tts-server` :9511.

---

## 1. Методы

| Method | Path | Назначение |
|--------|------|------------|
| `GET` | `/health` | Liveness / readiness + upstreams |
| `GET` | `/v1/models` | Список TTS-моделей + capabilities |
| `GET` | `/v1/models/{model_id}` | Паспорт одной модели |
| `POST` | `/v1/audio/speech` | Синтез речи |

---

## 2. `GET /health`

```json
{
  "status": "ok",
  "version": "0.1.0",
  "upstreams": {
    "qwen3-tts": "ok",
    "f5-tts": "ok"
  }
}
```

`status`: `ok`, если оба upstream отвечают; `degraded`, если один; `error`, если ни одного.

---

## 3. Каталог моделей

Живой каталог — `GET /v1/models`. Ниже паспорт того, что реально обслуживает gateway.

Один процесс `qwen3-tts-server` публикует три модели. Родителя `qwen3-tts` и поля `components` нет. `load`/`unload` по id снимает только этот чекпоинт и не выгружает соседние. Синтез незагруженной модели — `409` `model_not_loaded`, веса сами не грузятся.

### `qwen3-tts-custom`

«Qwen3 CustomVoice». Пресет-голоса CustomVoice 1.7B. Голос, язык и `instructions`. Референса нет: `input_references` → `400`.

Голоса: `vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `ryan`, `aiden`, `ono_anna`, `sohee`.

Языки: `Auto`, `Chinese`, `English`, `Japanese`, `Korean`, `German`, `French`, `Russian`, `Portuguese`, `Spanish`, `Italian`. По умолчанию на сервере `Russian` (`QWEN_TTS_LANGUAGE`).

`speed` 0.25–4.0 (ffmpeg atempo после синтеза). Форматы: `wav` (default), `mp3`, `pcm`.

### `qwen3-tts-clone`

«Qwen3 Voice Clone». Клон Base 1.7B. `input_references` обязателен (один клип). `ref_text` необязателен: если его нет, сервер клонирует по эмбеддингу диктора (x-vector). Полей `voice` и `instructions` нет. Язык и `speed` — как у CustomVoice.

### `qwen3-tts-design`

«Qwen3 Voice Design». Чекпоинт `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`. Тело: `input`, `language` и обязательный непустой `instruct` (описание голоса). Пресета `voice` и `input_references` нет: оба поля → `400`. `instructions` тоже не принимается. Язык и `speed` — как у CustomVoice. Пустой `instruct` → `400` `missing_parameter`.

Локальные веса: `QWEN_TTS_DESIGN_MODEL` или каталог `models/qwen3/voice-design` с `config.json`, иначе репозиторий Hugging Face. Старт процесса этот чекпоинт не грузит.

### `f5-tts`

Клон с одного референса. `ref_text` обязателен. `speed` 0.5–2.0 (нативный параметр F5). Формат только `wav`. Полей `voice`, `language`, `instructions` нет.

Текст поддерживает разметку ударений: знак `+` непосредственно перед ударной гласной (`прив+ет`). Для качества рекомендуется поставить `+` перед всеми ударными гласными во фразе.

### Типы `supported_parameters` (speech)

| type | Смысл |
|------|--------|
| `enum` | список голосов / форматов / языков |
| `range` | `speed` |
| `boolean` | флаг |
| `unknown` | поле принимается, фиксированного списка нет |
| `string` | свободный текст (`instructions`, `instruct`) |

### Особые правила в паспорте

| Поле паспорта | Смысл |
|---------------|--------|
| `voice.references: "excluded"` | нельзя одновременно `voice` и nonempty `input_references`; `instructions` в этом режиме тоже нельзя |
| `input_modalities[].supported_inputs.references` | min/max ref-аудио, когда массив передан. Для модели без `voice` массив обязателен |
| `ref_text: "required" \| "optional"` | нужен ли текст референса |

**Отсутствие ключа** = параметр не поддерживается → **400** в strict.

Без `voice` `qwen3-tts-custom` отвечает `400 missing_parameter` (`voice`). Без референса `qwen3-tts-clone` отвечает `400 missing_parameter` (`input_references`). Без `instruct` `qwen3-tts-design` отвечает `400 missing_parameter` (`instruct`). `owned_by` трёх моделей Qwen — `qwen3-tts-server`. В `/health` ключ `upstreams.qwen3-tts` — это процесс, не id каталога.

---

## 4. `POST /v1/audio/speech`

### 4.1 Content type

`application/json`.

### 4.2 Поля запроса

| Поле | Обяз. | Тип | Зачем |
|------|-------|-----|--------|
| `model` | да | string | id из каталога |
| `input` | да | string | текст для озвучки, до 8000 символов |
| `voice` | условно | string | голос из enum; обязателен для `qwen3-tts-custom` |
| `language` | нет | string | язык из enum модели |
| `speed` | нет | number | темп; проверить range модели |
| `instructions` | нет | string | стиль/эмоция/тон. Только у `qwen3-tts-custom` |
| `instruct` | условно | string | описание голоса. Обязателен для `qwen3-tts-design`, у остальных моделей не принимается |
| `input_references` | условно | array | обязателен для `qwen3-tts-clone` и `f5-tts` |
| `response_format` | нет | string | `wav` (default) \| `mp3` \| `pcm` — по паспорту модели |

Неизвестное поле при `STRICT=true` → `400 unsupported_parameter`.

#### `input_references` (v0.1)

Только **audio**:

```json
{
  "input_references": [
    {
      "type": "audio",
      "data": "<base64>",
      "format": "wav",
      "ref_text": "Текст, который произносится в референсе"
    }
  ]
}
```

Либо URL (удобнее больших файлов):

```json
{
  "type": "audio",
  "url": "http://127.0.0.1:9000/api/runs/.../ref.wav",
  "ref_text": "..."
}
```

Ровно одно из `data` или `url`. Размер аудио до 25 МБ. `url` — только `http`/`https`.

`ref_text` обязателен, если в паспорте `ref_text: "required"` (F5-TTS).

### 4.3 Ответ

**Успех:** сырой audio bytestream.

| Header | Значение |
|--------|----------|
| `Content-Type` | `audio/wav` / `audio/mpeg` / `audio/pcm` по `response_format` |
| `X-Model-Id` | id модели |
| `X-Sample-Rate` | частота дискретизации модели (до atempo она не меняется) |
| `X-Duration-Sec` | длительность отданного аудио |

Тело: bytes.

**Ошибка:** `application/json` с объектом `error` (см. §5).

### 4.4 Поведение параметров

| Ситуация | Поведение |
|----------|-----------|
| неизвестная модель | 404 `model_not_found` |
| `voice` не в enum | 400 `invalid_parameter` |
| `qwen3-tts-custom` без `voice` | 400 `missing_parameter` |
| `qwen3-tts-custom` с `input_references` | 400 `unsupported_parameter` |
| `qwen3-tts-clone` без референса | 400 `missing_parameter` |
| `voice` или `instructions` у `qwen3-tts-clone` | 400 `unsupported_parameter` |
| `qwen3-tts-design` без `instruct` | 400 `missing_parameter` |
| `voice`, `instructions` или `input_references` у `qwen3-tts-design` | 400 `unsupported_parameter` |
| модель не загружена | 409 `model_not_loaded`, веса не грузятся |
| `speed` вне range | 400 |
| `instructions` / `instruct` / `language` / `voice` при отсутствии в capabilities | 400 |
| `input_references` при отсутствии audio modality | 400 |
| F5 без референса | 400 `missing_parameter` |
| клон без `ref_text`, а модель `ref_text: required` | 400 `missing_parameter` |
| upstream не запущен | 503 `backend_unavailable` |

---

## 5. Ошибки

```json
{
  "error": {
    "message": "Model f5-tts requires input_references with ref_text",
    "type": "invalid_request_error",
    "code": "missing_parameter",
    "param": "input_references[0].ref_text"
  }
}
```

Коды: `unsupported_parameter`, `missing_parameter`, `invalid_parameter`, `model_not_found`, `backend_unavailable`.

---

## 6. Требования к model-backend

Адаптер приводит контракт gateway к native API модели.

Минимум для новой модели:

1. Запись в каталоге с честными `supported_parameters` / `input_modalities`.
2. `POST /v1/audio/speech` → audio bytes.
3. `GET /health`.

Сейчас:

| id | Native |
|----|--------|
| `qwen3-tts-custom` | `qwen_tts.Qwen3TTSModel.generate_custom_voice` |
| `qwen3-tts-clone` | `qwen_tts.Qwen3TTSModel.generate_voice_clone` |
| `qwen3-tts-design` | `qwen_tts.Qwen3TTSModel.generate_voice_design(text, instruct, language=..., non_streaming_mode=True, do_sample=True)` |
| `f5-tts` | `f5_tts.api.F5TTS.infer` |

---

## 7. Совместимость с AI Hub

| Сейчас в хабе | Маппинг на контракт |
|---------------|---------------------|
| `input` / `text` | `input` |
| `voice` / `speaker` | `voice` |
| `speed` | `speed` |
| F5 `ref_file` + `ref_text` | `input_references[0]` + `ref_text` |
| style / instruct у CustomVoice | `instructions` |
| описание голоса Voice Design | `instruct` |
| ответ WAV | `response_format=wav` |

Хабу достаточно `TTS_API_URL=http://127.0.0.1:9500` вместо прямых вызовов студий на :9300 и :9310.

---

## 8. Вне v0.1 (явно)

| Отложено | Почему |
|----------|--------|
| Multi-speaker `input` turns | редко для LAN MVP |
| Image/video references | Seed-Audio и т.п. |
| `output_delivery=url` | лишний storage |
| Streaming SSE partial audio | отдельная фаза |
| Realtime duplex | отдельный контракт |

---

## 9. История

| Версия | Дата | Изменение |
|--------|------|-----------|
| 0.1 | 2026-12-04 | Первый контракт: speech + voices/speed/instructions/clone refs + capabilities |
| 0.1 | 2026-12-04 | Порт gateway **9500** (9410 занят whisper). Каталог приведён к Qwen3 CustomVoice+Base и F5. Пример `piper-demo` убран |
| 0.1 | 2026-12-10 | У `f5-tts` в паспорте и `description` зафиксирована разметка ударений: `+` перед ударной гласной |
| 0.1 | 2026-12-15 | Qwen: две модели одного сервера, `qwen3-tts-custom` и `qwen3-tts-clone`. Родителя и `components` нет. `load`/`unload` по id. Незагруженная модель — 409 |
| 0.1 | 2026-12-15 | Третья модель `qwen3-tts-design` («Qwen3 Voice Design»): `input`, `language`, обязательный `instruct`. Пресета и референса нет. `load`/`unload` по id не снимает CustomVoice и Voice Clone |
