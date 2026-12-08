from __future__ import annotations

import logging
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from app import config
from app.engine import engine
from tts_common.errors import api_error
from tts_common.lifecycle import F5_MODEL_ID, ModelNotLoaded, cuda_reserved_mb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("f5-tts")

app = FastAPI(title="f5-tts-server", version="0.1.0")


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    return api_error(400, f"Invalid request body: {exc.errors()[0]['msg']}", code="invalid_parameter")


@app.on_event("startup")
def _startup() -> None:
    engine.prepare()
    if config.PRELOAD:
        engine.preload()


def _result(result: tuple[int, dict[str, Any]]) -> JSONResponse:
    code, body = result
    return JSONResponse(status_code=code, content=body)


def _entry() -> dict[str, Any]:
    status = engine.slot.status()
    return {
        "id": config.MODEL_ID,
        "object": "model",
        "owned_by": "f5-tts-server",
        "name": "F5-TTS",
        "status": status,
        "components": [{"id": F5_MODEL_ID, "status": dict(status)}],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    import os

    return {
        "status": "ok",
        "service": "f5-tts-server",
        "runtime": os.getenv("RUNTIME", "auto"),
        "model_id": config.MODEL_ID,
        "device": engine.device,
        "checkpoint": engine.checkpoint or config.MODEL_NAME,
        "vocab": engine.vocab or "package-default",
        "loaded": engine.slot.holding_weights(),
        "vram_mb": cuda_reserved_mb(),
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {"object": "list", "data": [_entry()]}


@app.post("/v1/models/{model_id:path}/load")
def load_model(model_id: str) -> JSONResponse:
    mid = unquote(model_id or "").strip()
    if mid != config.MODEL_ID:
        return api_error(404, f"Model not found: {mid}", code="model_not_found", param="model")
    return _result(engine.slot.request_load(model_id=config.MODEL_ID))


@app.post("/v1/models/{model_id:path}/unload")
def unload_model(model_id: str) -> JSONResponse:
    mid = unquote(model_id or "").strip()
    if mid != config.MODEL_ID:
        return api_error(404, f"Model not found: {mid}", code="model_not_found", param="model")
    return _result(engine.slot.request_unload(model_id=config.MODEL_ID))


@app.post("/v1/audio/speech")
async def speech(request: Request) -> Response:
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return api_error(400, "Request body must be JSON", code="invalid_parameter")
    if not isinstance(body, dict):
        return api_error(400, "Request body must be a JSON object", code="invalid_parameter")
    model_id = body.get("model") or config.MODEL_ID
    if model_id != config.MODEL_ID:
        return api_error(404, f"Model not found: {model_id}", code="model_not_found", param="model")
    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        return api_error(400, "input is required", code="missing_parameter", param="input")
    try:
        payload, media, sample_rate, duration = engine.synthesize(
            text,
            speed=body.get("speed"),
            response_format=body.get("response_format") or "wav",
            references=body.get("input_references"),
        )
    except ModelNotLoaded as exc:
        return api_error(409, str(exc), code="model_not_loaded", param="model")
    except FileNotFoundError as exc:
        return api_error(400, str(exc), code="invalid_parameter")
    except ValueError as exc:
        return api_error(400, str(exc), code="invalid_parameter")
    except Exception as exc:  # noqa: BLE001
        log.exception("synthesis failed")
        return api_error(500, f"Synthesis failed: {exc}", code="backend_unavailable", err_type="server_error")
    return Response(
        content=payload,
        media_type=media,
        headers={
            "X-Model-Id": config.MODEL_ID,
            "X-Sample-Rate": str(sample_rate),
            "X-Duration-Sec": f"{duration:.3f}",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=False)
