# Continuity — audio-tts

Handoff между сессиями и устройствами. Обновляй в конце работы (или когда переключаешь ПК).  
Не пиши полные транскрипты — только сжатый контекст, чтобы продолжить без потери нити.

## Текущий фокус

- Контракт load/unload на шлюзе `:9500` и model servers `:9510` / `:9511`. Хаб ещё не переведён (`weights: model` — отдельная задача хаба).

## Недавно сделано

- **Связка с audio-stt и хабом** (2026-12-10): README, AGENTS и этот контракт фиксируют совместную разработку. Новый приём переносится в `../audio-stt` (или в CONTINUITY объясняется, почему нет), контракт обновляется, хаб подключает его в `adapters/tts.py`.
- `tts_common.lifecycle.WeightSlot`: состояния unloaded/loading/loaded/unloading/error, пустое тело load/unload, `status.device` из env процесса.
- Qwen `qwen3-tts`: load → custom, unload → custom+clone, GET отдаёт components. F5: id `f5-tts`, `owned_by` `f5-tts-server`.
- Речь по незагруженным весам — 409 `model_not_loaded`, без автозагрузки.
- Шлюз дописывает status (и components у qwen) из upstream GET. Недоступный upstream: `status.value=error`, `device=null`. load/unload проксируются: qwen load бьёт в `qwen3-tts-custom`, unload — в оба компонента.
- `compose/docker-compose.yml` — проект `audio-tts`. Сервисы `qwen3-tts-cuda` / `qwen3-tts-cpu`, `f5-tts-cuda` / `f5-tts-cpu`, `tts-gateway`. `PRELOAD=false`. cpu/cuda yml оставлены ярлыками.
- Unit-тесты без весов: `tests/test_gateway.py`, `tests/test_model_lifecycle.py` — 39 passed.

## Открыто / блокеры

- Клон Qwen не грузится кнопкой хаба, пока шлюз не отдаёт id `qwen3-tts-clone` (см. ROADMAP Next).
- В образе нет SoX (`sox: not found` при импорте). На load/unload не влияет.

## Решения «почему так»

- Устройство не принимается в теле `load`. `status.device` — строка процесса (`cpu`, `cuda`, `cuda:0`), даже когда веса выгружены.
- `torch.cuda.empty_cache()` только если строка устройства начинается с `cuda`.
- Общий автомат в `packages/tts_common/tts_common/lifecycle.py`, серверы не склеивались в один пакет `app`.

## Следующий шаг

- CUDA-образ Qwen пересобран и проверен: Python 3.11.18 (deadsnakes) и `torch==2.15.0+cu134`. `load` пресета на GPU занимает ~4.5 ГиБ, `unload` отдаёт видеопамять. Системный `python3.11` Ubuntu 22.04 (`3.11.0~rc1`) больше не использовать.

## Ссылки

- План развития: [`ROADMAP.md`](ROADMAP.md)
- Агентский контекст: [`../AGENTS.md`](../AGENTS.md)
- Контракт речи: [`TTS_CONTRACT_v0.1.md`](TTS_CONTRACT_v0.1.md)
- Контракт lifecycle (хаб): `D:\mycode\ai-hub\docs\MODEL_LIFECYCLE_CONTRACT.md`
- Runtime: [`RUNTIME.md`](RUNTIME.md)
