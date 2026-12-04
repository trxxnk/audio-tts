# qwen3-tts-server

Qwen3-TTS, порт **9510**. Контрактный `POST /v1/audio/speech` для модели `qwen3-tts`.

- Preset-голоса: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (или локальный `QWEN_TTS_MODEL`). Грузится на старте.
- Клон по одному референсу: `Qwen/Qwen3-TTS-12Hz-1.7B-Base`. Грузится на первом таком запросе. Без `ref_text` используется x-vector. По умолчанию в памяти одна модель (`QWEN_TTS_KEEP_BOTH=false`).
- `speed` применяется через ffmpeg `atempo` после синтеза. Форматы: wav, mp3, pcm.

```powershell
pip install -e ..\..\packages\tts_common
pip install -r requirements.cuda.txt   # или requirements.cpu.txt
python -m app.main
```
