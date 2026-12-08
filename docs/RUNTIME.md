# CPU / CUDA runtime

Model servers ship **two images**:

| Image tag | Base | Назначение |
|-----------|------|------------|
| `audio-tts/<svc>:cpu` | `python:3.11-slim` | CPU wheels torch |
| `audio-tts/<svc>:cuda` | `nvidia/cuda:12.4.1-cudnn-runtime` | CUDA wheels torch + NVIDIA runtime |

`tts-gateway` всегда CPU: он только проверяет запрос и проксирует байты.
Qwen CUDA ставит Python 3.11 из deadsnakes и `torch==2.15.0+cu134`. Системный пакет Ubuntu — это 3.11.0rc1 без `sys.get_int_max_str_digits`, и на нём `import qwen_tts` падает.

## Docker Compose

```bash
# Канонический проект audio-tts: один CPU- или GPU-контейнер на порт, шлюз без профиля.
docker compose -f compose/docker-compose.yml --env-file .env up -d tts-gateway qwen3-tts-cuda f5-tts-cuda
docker compose -f compose/docker-compose.yml --env-file .env up -d tts-gateway qwen3-tts-cpu f5-tts-cpu

# Ярлыки «всё CPU» / «всё GPU» (старые имена сервисов)
docker compose -f compose/docker-compose.cpu.yml --env-file .env up --build
docker compose -f compose/docker-compose.cuda.yml --env-file .env up --build
```

`load` / `unload` только двигают веса внутри уже запущенного контейнера. Устройство — это какой контейнер поднят (`QWEN_TTS_DEVICE` / `F5_TTS_DEVICE`), не поле запроса. В каноническом файле `PRELOAD=false`.

Веса смонтированы в `/models/qwen3` и `/models/f5`. Пустой каталог при первом старте докачивает модель с Hugging Face. Хостовые пути из `.env` (`D:/download-models/...`) в контейнер не передаются: compose задаёт устройство и `AUDIO_TTS_MODELS_ROOT` сам.

## Локальный venv

Один venv — один runtime. Не ставьте CPU torch и CUDA torch в одно окружение.

```powershell
cd D:\mycode\audio-tts
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e packages\tts_common
pip install -r gateway\tts-gateway\requirements.txt

# каждый model server — свой venv, cpu ИЛИ cuda
pip install -r servers\qwen3-tts-server\requirements.cuda.txt
pip install -r servers\f5-tts-server\requirements.cuda.txt
```

CPU-образ фиксирует `QWEN_TTS_DEVICE=cpu` / `F5_TTS_DEVICE=cpu` и `float32`. CUDA-образ — `cuda:0` / `cuda` и `bfloat16` для Qwen.

## Env, которые фиксирует образ

| Сервис | CPU image | CUDA image |
|--------|-----------|------------|
| qwen3-tts-server | `cpu`, `float32`, `sdpa` | `cuda:0`, `bfloat16`, `sdpa` |
| f5-tts-server | `F5_TTS_DEVICE=cpu` | `F5_TTS_DEVICE=cuda` |
| tts-gateway | CPU | CPU |
