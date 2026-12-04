# F5-TTS

Веса не коммитятся. Сервер ищет их так:

1. `F5_TTS_CKPT` — файл `.safetensors` (для русского чекпоинта нужен ещё `F5_TTS_VOCAB`).
2. `models/f5/model_last_inference.safetensors`, `models/f5/model.safetensors` или единственный `*.safetensors` в `models/f5`. Рядом может лежать `models/f5/vocab.txt`.
3. Иначе качается официальный `F5TTS_v1_Base` в `models/f5/hub`.
