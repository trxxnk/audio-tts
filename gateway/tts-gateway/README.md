# tts-gateway

Единственная точка входа клиентов. Порт **9500**.

- `GET /health` — liveness и статусы upstream
- `GET /v1/models` — каталог capabilities
- `POST /v1/audio/speech` — строгая проверка и прокси на model server

Upstream: `QWEN_TTS_URL` (`http://127.0.0.1:9510`), `F5_TTS_URL` (`http://127.0.0.1:9511`).

```powershell
pip install -e ..\..\packages\tts_common
pip install -r requirements.txt
python -m app.main
```
