# Roadmap — audio-tts

Планы развития без дневникового шума. Детали текущей сессии — в [`CONTINUITY.md`](CONTINUITY.md).

## Now

-

## Next

- Клон Qwen через хаб: публичный `POST /v1/models/qwen3-tts/load` грузит только `qwen3-tts-custom`. `qwen3-tts-clone` грузится отдельным `POST` на model server `:9510`, шлюз этот id не публикует. Речь с `input_references` при незагруженном clone — 409 `model_not_loaded`. Если клон должен включаться из монитора хаба, нужен явный id или команда на шлюзе, без автозагрузки внутри `/v1/audio/speech`.
- Прогон Docker на RTX: порты 9500/9510/9511 сейчас заняты нативными процессами. Поднять `qwen3-tts-cuda` или `qwen3-tts-cpu` (не оба), `load` без тела, увидеть `status.device`, `unload`, процесс остаётся живым.

## Later / ideas

-

## Не делаем (пока)

- Параметр `device` в теле `load`. CPU и GPU — разные образы и контейнеры.
