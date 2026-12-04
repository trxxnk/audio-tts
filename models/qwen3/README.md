# Qwen3-TTS

Веса не коммитятся. Сервер ищет их так:

| Роль | Порядок |
|------|---------|
| Preset voices | `QWEN_TTS_MODEL`, иначе `models/qwen3/custom` (если есть `config.json`), иначе `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` |
| Clone | `QWEN_TTS_CLONE_MODEL`, иначе `models/qwen3/base`, иначе `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |

Скачивание с Hugging Face попадает в `models/qwen3/hub` (`HF_HOME`).

Чтобы переиспользовать уже скачанную CustomVoice, положите каталог с `config.json` в `models/qwen3/custom` или укажите `QWEN_TTS_MODEL`.
