# AGENTS.md — audio-tts

Контекст для AI-агентов. Monorepo локального **TTS**-стека по тому же паттерну, что STT в [`../audio-stt`](../audio-stt).

Перед работой / при смене устройства читай [`docs/CONTINUITY.md`](docs/CONTINUITY.md). План: [`docs/ROADMAP.md`](docs/ROADMAP.md).  
Контракт: [`docs/TTS_CONTRACT_v0.1.md`](docs/TTS_CONTRACT_v0.1.md).  
CPU/CUDA: [`docs/RUNTIME.md`](docs/RUNTIME.md).  
Обзор: [`README.md`](README.md).

## Вместе с audio-stt и AI Hub

Этот репозиторий, [`../audio-stt`](../audio-stt) и [`../ai-hub`](../ai-hub) развиваются как один продукт. Шлюз, model servers, пара образов cpu/cuda и lifecycle весов устроены одинаково. Удачный приём (ошибки, health, load/unload, capabilities, сборка, corporate CA) переносится в audio-stt, когда он там уместен, и обратно. Стеки остаются раздельными: один gateway не обслуживает и речь, и транскрибацию; порты 9400–9413 не занимать.

Правка, которую видит клиент, сделана, когда:

1. Обновлены [`docs/TTS_CONTRACT_v0.1.md`](docs/TTS_CONTRACT_v0.1.md) и, если затронут lifecycle, [`../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md`](../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md).
2. В audio-stt тот же приём уже есть, либо в его `docs/CONTINUITY.md` записано, почему перенос не нужен.
3. Хаб умеет этим пользоваться: каталог и `models.yaml`, `backend/app/adapters/tts.py`, страницы Речь и Монитор. Поле, которое есть только в этом репозитории, хаб не вызовет.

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
| Shared | `packages/tts_common` | errors, paths, wav/mp3/pcm, reference files, lifecycle весов |
| Compose | `compose/docker-compose.yml` | Проект `audio-tts`. `*-cuda` (profile `gpu`) и `*-cpu` (profile `cpu`) делят порт и алиас. Шлюз без профиля |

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

Qwen3: `voice` и `input_references` взаимоисключающие. `instructions` только с preset-голосом. Клон без `ref_text` идёт в x-vector. В памяти по умолчанию одна из двух Qwen-моделей (`QWEN_TTS_KEEP_BOTH=false`). Публичный `load` `qwen3-tts` грузит только custom; `unload` снимает custom и clone. Речь по незагруженному компоненту — HTTP 409 `model_not_loaded`, без скрытой загрузки.

F5: референс и `ref_text` обязательны, ответ только `wav`.

## Веса

- Корень: `models/` или `AUDIO_TTS_MODELS_ROOT`.
- `PRELOAD=false`: процесс отвечает на `/health` и `/v1/models` без весов. Скачивание — на `load`, не при старте. Без MOCK.
- Локальные пути этой машины задаются в `.env` (не в git): CustomVoice и русский F5 в `D:\download-models\...`.
- Docker не получает эти Windows-пути. Он монтирует `models/qwen3` и `models/f5`.

## CPU / CUDA

`requirements.cpu.txt` / `requirements.cuda.txt`, `Dockerfile.cpu` / `Dockerfile.cuda`.

```bash
docker compose -f compose/docker-compose.yml --env-file .env up -d tts-gateway qwen3-tts-cuda f5-tts-cuda
docker compose -f compose/docker-compose.cpu.yml --env-file .env up --build
docker compose -f compose/docker-compose.cuda.yml --env-file .env up --build
```

`cpu`/`cuda` файлы — ярлыки всего стека. Канонический файл не поднимает оба варианта одного порта. `POST /v1/models/{id}/load|unload` с пустым телом; `status.device` в `GET /v1/models` только показывает устройство процесса.

Маршруты живут в `servers/*`, не в шлюзе. Шлюз их только проксирует. Правка контракта — оба слоя и пересборка их образов (`:cpu` и `:cuda`) вместе. Файл в git при старом теге на порту — контракт не сделан. Проверка и таблица «кто реализует» — в [`../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md`](../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md).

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
