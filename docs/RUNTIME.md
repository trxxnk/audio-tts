# CPU / CUDA runtime

Model servers ship **two images**:

| Image tag | Base | Назначение |
|-----------|------|------------|
| `audio-tts/<svc>:cpu` | `python:3.11-slim` | CPU wheels torch |
| `audio-tts/<svc>:cuda` | `nvidia/cuda:12.4.1-cudnn-runtime` | torch cu124 + NVIDIA runtime |

`tts-gateway` всегда CPU: он только проверяет запрос и проксирует байты.

## Docker Compose

```bash
# CPU
docker compose -f compose/docker-compose.cpu.yml --env-file .env up --build

# CUDA (NVIDIA Container Toolkit)
docker compose -f compose/docker-compose.cuda.yml --env-file .env up --build
```

`compose/docker-compose.yml` подключает CPU-файл.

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
