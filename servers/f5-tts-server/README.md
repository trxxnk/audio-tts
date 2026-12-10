# f5-tts-server

F5-TTS, порт **9511**. Контрактный `POST /v1/audio/speech` для модели `f5-tts`.

Нужен один референс и `ref_text`. Ответ только `wav`. `speed` — нативный параметр F5 (0.5–2.0).

Ударение в тексте: `+` перед ударной гласной (`прив+ет`). Для качества знак лучше стоит перед каждой ударной гласной.

Чекпоинт: `F5_TTS_CKPT` + `F5_TTS_VOCAB`, либо файл в `models/f5/`, либо скачивание `F5TTS_v1_Base`.

```powershell
pip install -e ..\..\packages\tts_common
pip install -r requirements.cuda.txt   # или requirements.cpu.txt
python -m app.main
```
