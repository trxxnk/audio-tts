from __future__ import annotations

from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import config
from app.catalog import MODELS, get_model, public_model
from app.proxy import forward_speech, probe
from app.validate import validate_speech
from tts_common.errors import api_error

app = FastAPI(title="tts-gateway", version=config.VERSION)


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    return api_error(400, f"Invalid request body: {exc.errors()[0]['msg']}", code="invalid_parameter")


@app.get("/health")
async def health() -> dict[str, Any]:
    upstreams = {
        "qwen3-tts": await probe(config.QWEN_URL),
        "f5-tts": await probe(config.F5_URL),
    }
    if all(value == "ok" for value in upstreams.values()):
        status = "ok"
    elif any(value == "ok" for value in upstreams.values()):
        status = "degraded"
    else:
        status = "error"
    return {"status": status, "version": config.VERSION, "upstreams": upstreams}


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {"object": "list", "data": [public_model(model) for model in MODELS]}


@app.get("/v1/models/{model_id:path}")
def get_one_model(model_id: str) -> Any:
    model = get_model(unquote(model_id))
    if model is None:
        return api_error(404, f"Model not found: {model_id}", code="model_not_found")
    return public_model(model)


@app.post("/v1/audio/speech")
async def speech(request: Request) -> Any:
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return api_error(400, "Request body must be JSON", code="invalid_parameter")
    if not isinstance(body, dict):
        return api_error(400, "Request body must be a JSON object", code="invalid_parameter")

    model_id = body.get("model")
    if not isinstance(model_id, str) or not model_id.strip():
        return api_error(400, "model is required", code="missing_parameter", param="model")
    model = get_model(model_id)
    if model is None:
        return api_error(404, f"Model not found: {model_id}", code="model_not_found", param="model")

    from fastapi import HTTPException

    try:
        payload = validate_speech(model, body)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail), "type": "invalid_request_error", "code": "invalid_parameter"}
        return JSONResponse(status_code=exc.status_code, content={"error": detail})

    return await forward_speech(model, payload)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=False)
