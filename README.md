# audio-tts

Локальный TTS: model-серверы Qwen3 и F5 и **tts-gateway**. Клиенты ходят только в gateway.

## Вместе с audio-stt и AI Hub

`audio-tts`, [`../audio-stt`](../audio-stt) и [`../ai-hub`](../ai-hub) — один продукт. Удачное решение этого стека переносится в STT (и обратно), когда оно там уместно. Контракт [`docs/TTS_CONTRACT_v0.1.md`](docs/TTS_CONTRACT_v0.1.md) и контракт lifecycle в хабе обновляются в том же изменении. Хаб вызывает речь через gateway `:9500` и `ai-hub/backend/app/adapters/tts.py`. Для агентов — [`AGENTS.md`](AGENTS.md).

```
audio-tts/
  docs/TTS_CONTRACT_v0.1.md
  docs/RUNTIME.md
  packages/tts_common/
  servers/
    qwen3-tts-server/          :9510
    f5-tts-server/             :9511
  gateway/
    tts-gateway/               :9500
  models/                      # веса, автоскачивание при первом старте
    qwen3/
    f5/
  compose/docker-compose.yml          # канонический проект; cpu/cuda — ярлыки
```

## Модели gateway

| id | Backend | Что нужно в запросе |
|----|---------|---------------------|
| `qwen3-tts` | qwen3-tts-server | `voice` **или** один `input_references` (клон). Вместе нельзя |
| `f5-tts` | f5-tts-server | один `input_references` и `ref_text` |

У `f5-tts` ударение в тексте — знак `+` перед ударной гласной. Для качества его лучше поставить перед каждой ударной гласной.

Голоса Qwen3: `vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `ryan`, `aiden`, `ono_anna`, `sohee`.

## Веса

| Сервис | Куда | Если каталог пуст |
|--------|------|-------------------|
| qwen3 preset | `QWEN_TTS_MODEL` или `models/qwen3/custom` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` |
| qwen3 clone | `QWEN_TTS_CLONE_MODEL` или `models/qwen3/base` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |
| f5 | `F5_TTS_CKPT` или `models/f5/*.safetensors` | `F5TTS_v1_Base` с Hugging Face |

На этой машине локальный запуск читает уже скачанные веса из `.env` (`D:/download-models/...`). Docker монтирует `models/` и качает сам, если каталог пуст.

## CPU / CUDA

См. [`docs/RUNTIME.md`](docs/RUNTIME.md).

```bash
docker compose -f compose/docker-compose.yml --env-file .env up -d tts-gateway qwen3-tts-cuda f5-tts-cuda
docker compose -f compose/docker-compose.cpu.yml --env-file .env up --build
docker compose -f compose/docker-compose.cuda.yml --env-file .env up --build
```

## Локальный запуск (Windows)

Три процесса. У model-серверов должны быть torch и пакеты модели (`requirements.cuda.txt` или `requirements.cpu.txt`). Gateway — без torch.

```powershell
cd D:\mycode\audio-tts
$env:PYTHONPATH = "D:\mycode\audio-tts\packages\tts_common;D:\mycode\audio-tts\gateway\tts-gateway"
python -m app.main
```

```powershell
cd D:\mycode\audio-tts\servers\qwen3-tts-server
$env:PYTHONPATH = "D:\mycode\audio-tts\packages\tts_common;D:\mycode\audio-tts\servers\qwen3-tts-server"
python -m app.main
```

```powershell
cd D:\mycode\audio-tts\servers\f5-tts-server
$env:PYTHONPATH = "D:\mycode\audio-tts\packages\tts_common;D:\mycode\audio-tts\servers\f5-tts-server"
python -m app.main
```

Проверка:

```powershell
curl http://127.0.0.1:9500/health
curl http://127.0.0.1:9500/v1/models
curl -X POST http://127.0.0.1:9500/v1/audio/speech `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"qwen3-tts\",\"input\":\"Привет\",\"voice\":\"dylan\",\"language\":\"Russian\"}" `
  --output hello.wav
```

## Демо-стенд

Gradio-клиент только к gateway, по тому же принципу, что `audio-stt` :9420. В Docker страница живёт на шлюзе: http://127.0.0.1:9500/ui (`TTS_UI=0` выключает). Отдельный процесс: `.\scripts\start_demo.ps1` → http://127.0.0.1:9520.

Список полей берётся из `GET /v1/models` и меняется вместе с моделью. Выбор модели — справа от заголовка. Рядом со статусом весов: `загружается`, `выгружается`, `загружена`, `не загружена`.

Параметр, который модель сама не принимает, помечен `*`. Под ним строка «* обработка бэкенда, не параметр модели»: у Qwen это `speed` (ffmpeg `atempo` после синтеза) и `response_format`; у F5 — только `response_format`. `speed` у F5 — аргумент самой модели (0.5–2.0).

**Synthesize** перед речью выгружает другую уже загруженную модель и загружает выбранную через публичные `load` / `unload`. Внутри `POST /v1/audio/speech` автозагрузки нет. Клон Qwen эта кнопка не поднимает: публичный `load` `qwen3-tts` грузит только пресет.

В Status при переключении весов отображается прогресс, а при синтезе — анимация и прошедшее время. Процент и прогноз времени загрузки приблизительные, а не реальные измерения модели.

«Use via API» внизу страницы — документация клиента Gradio (`/synthesize`), не контракт шлюза.

## Порты

| Сервис | Порт |
|--------|------|
| tts-gateway | 9500 |
| qwen3-tts-server | 9510 |
| f5-tts-server | 9511 |
| tts demo (Gradio) | 9520 |

Не занимать 9400–9413 (audio-stt). Старые студии `qwen3-tts-studio` :9300 и `f5-tts-misha2410` :9310 этот репозиторий не трогает.
