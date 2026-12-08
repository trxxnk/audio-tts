from __future__ import annotations

import logging
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from app import config
from app.engine import engine
from tts_common.errors import api_error
from tts_common.lifecycle import (
    QWEN_CLONE_ID,
    QWEN_CUSTOM_ID,
    ModelNotLoaded,
    aggregate_status,
    cuda_reserved_mb,
    unload_many,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("qwen3-tts")

app = FastAPI(title="qwen3-tts-server", version="0.1.0")

_SLOTS = {
    QWEN_CUSTOM_ID: engine.custom_slot,
    QWEN_CLONE_ID: engine.clone_slot,
}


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


def _unknown(model_id: str) -> JSONResponse:
    return api_error(404, f"Model not found: {model_id}", code="model_not_found", param="model")


def _catalog_entry() -> dict[str, Any]:
    custom = engine.custom_slot.status()
    clone = engine.clone_slot.status()
    return {
        "id": config.MODEL_ID,
        "object": "model",
        "owned_by": "qwen3-tts-server",
        "name": "Qwen3 TTS",
        "status": aggregate_status([custom, clone]),
        "components": [
            {"id": QWEN_CUSTOM_ID, "status": custom},
            {"id": QWEN_CLONE_ID, "status": clone},
        ],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    import os

    return {
        "status": "ok",
        "service": "qwen3-tts-server",
        "runtime": os.getenv("RUNTIME", "auto"),
        "model_id": config.MODEL_ID,
        "device": engine.device,
        "dtype": engine.dtype_name,
        "custom_model": engine.custom_source,
        "clone_model": engine.clone_source,
        "custom_loaded": engine.custom_slot.holding_weights(),
        "clone_loaded": engine.clone_slot.holding_weights(),
        "vram_mb": cuda_reserved_mb(),
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {"object": "list", "data": [_catalog_entry()]}


@app.post("/v1/models/{model_id:path}/load")
def load_model(model_id: str) -> JSONResponse:
    mid = unquote(model_id or "").strip()
    if mid == config.MODEL_ID:
        return _result(engine.custom_slot.request_load(model_id=config.MODEL_ID))
    slot = _SLOTS.get(mid)
    if slot is None:
        return _unknown(mid)
    return _result(slot.request_load())


@app.post("/v1/models/{model_id:path}/unload")
def unload_model(model_id: str) -> JSONResponse:
    mid = unquote(model_id or "").strip()
    if mid == config.MODEL_ID:
        return _result(unload_many([engine.custom_slot, engine.clone_slot], config.MODEL_ID))
    slot = _SLOTS.get(mid)
    if slot is None:
        return _unknown(mid)
    return _result(slot.request_unload())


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
            voice=body.get("voice"),
            language=body.get("language"),
            instructions=body.get("instructions"),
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
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content={"error": detail})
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
