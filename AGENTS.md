# AGENTS.md — audio-tts

Контекст для AI-агентов. Monorepo локального **TTS**-стека по тому же паттерну, что STT в [`../audio-stt`](../audio-stt).

Перед работой / при смене устройства читай [`docs/CONTINUITY.md`](docs/CONTINUITY.md). План: [`docs/ROADMAP.md`](docs/ROADMAP.md).  
Контракт: [`docs/TTS_CONTRACT_v0.1.md`](docs/TTS_CONTRACT_v0.1.md).  
CPU/CUDA: [`docs/RUNTIME.md`](docs/RUNTIME.md).  
Обзор: [`README.md`](README.md).

## Архитектура

```
Клиент (AI Hub, SDK)
        │
        ▼
  tts-gateway :9500          ← единственная точка входа
        │
        ├── qwen3-tts-server :9510
        └── f5-tts-server    :9511
```

| Слой | Путь | Правило |
|------|------|---------|
| Model servers | `servers/*` | Одна TTS-модель, свой HTTP, свои веса и deps |
| Gateway | `gateway/tts-gateway` | Каталог, capabilities, routing, strict validation |
| Shared | `packages/tts_common` | errors, paths, wav/mp3/pcm, reference files |
| Compose | `compose/docker-compose.{cpu,cuda}.yml` | Отдельные CPU/CUDA образы. Gateway всегда CPU |

## Порты

| Сервис | Порт | Примечание |
|--------|------|------------|
| tts-gateway | **9500** | клиенты только сюда |
| qwen3-tts-server | 9510 | отладка |
| f5-tts-server | 9511 | отладка |
| Gradio demo | 9520 | `gateway/tts-gateway/demo/app.py`, только HTTP к gateway |

Старые студии не заменяет и не останавливает: `qwen3-tts-studio` :9300, `f5-tts-misha2410` :9310.  
Карта LAN: `D:\mycode\services.md`. Не занимать 9400–9413 (audio-stt).

## Модели

| id | Backend | Веса |
|----|---------|------|
| `qwen3-tts` | qwen3-tts-server | CustomVoice 1.7B для `voice`; Base 1.7B, если пришёл `input_references` |
| `f5-tts` | f5-tts-server | `F5_TTS_CKPT` или официальный `F5TTS_v1_Base` |

Каталог: `gateway/tts-gateway/app/catalog.py`. Новая модель = сервер + запись в каталоге + честные `supported_parameters`.

Qwen3: `voice` и `input_references` взаимоисключающие. `instructions` только с preset-голосом. Клон без `ref_text` идёт в x-vector. В памяти по умолчанию одна из двух Qwen-моделей (`QWEN_TTS_KEEP_BOTH=false`).

F5: референс и `ref_text` обязательны, ответ только `wav`.

## Веса

- Корень: `models/` или `AUDIO_TTS_MODELS_ROOT`.
- Первый старт скачивает отсутствующие веса. Без MOCK.
- Локальные пути этой машины задаются в `.env` (не в git): CustomVoice и русский F5 в `D:\download-models\...`.
- Docker не получает эти Windows-пути. Он монтирует `models/qwen3` и `models/f5`.

## CPU / CUDA

`requirements.cpu.txt` / `requirements.cuda.txt`, `Dockerfile.cpu` / `Dockerfile.cuda`.

```bash
docker compose -f compose/docker-compose.cpu.yml --env-file .env up --build
docker compose -f compose/docker-compose.cuda.yml --env-file .env up --build
```

Теги: `audio-tts/<svc>:cpu|cuda`. Не смешивать CPU и CUDA torch в одном venv.

## Соглашения

- Клиенты → только gateway. Порты моделей — для отладки.
- Ошибки — JSON (`error.code`, `param`). `STRICT=true` по умолчанию.
- Код — английский; docs — русский.
- Windows upstream в `.env`: `127.0.0.1`.
- Секреты не в git.

## Не делать

- Не смешивать TTS и STT в одном gateway.
- Не тащить realtime duplex, multi-speaker turns, URL delivery (вне v0.1).
- Не занимать порты 9400–9413.
- Не подменять модели заглушками и демо-голосами.
