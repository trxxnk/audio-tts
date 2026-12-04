from __future__ import annotations

from typing import Any

import httpx
from fastapi.responses import Response

from app import config
from tts_common.errors import api_error


def backend_url(model: dict[str, Any]) -> str:
    backend = model.get("backend")
    if backend == "qwen":
        return config.QWEN_URL
    if backend == "f5":
        return config.F5_URL
    raise ValueError(f"unknown backend {backend}")


async def forward_speech(model: dict[str, Any], payload: dict[str, Any]) -> Response:
    base = backend_url(model)
    url = f"{base}/v1/audio/speech"
    try:
        async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT) as client:
            response = await client.post(url, json=payload)
    except httpx.RequestError as exc:
        return api_error(
            503,
            f"Backend unavailable ({base}): {exc}",
            code="backend_unavailable",
            err_type="server_error",
        )

    if response.status_code >= 400:
        try:
            body = response.json()
            if isinstance(body, dict) and "error" in body:
                return Response(content=response.content, status_code=response.status_code, media_type="application/json")
        except Exception:  # noqa: BLE001
            pass
        return api_error(
            502,
            f"Upstream {response.status_code}: {response.text[:400]}",
            code="backend_unavailable",
            err_type="server_error",
        )

    passthrough = {}
    for src, dest in (
        ("x-sample-rate", "X-Sample-Rate"),
        ("x-duration-sec", "X-Duration-Sec"),
    ):
        if src in response.headers:
            passthrough[dest] = response.headers[src]
    passthrough["X-Model-Id"] = str(model["id"])
    media = response.headers.get("content-type", "audio/wav").split(";")[0].strip() or "audio/wav"
    return Response(content=response.content, status_code=200, media_type=media, headers=passthrough)


async def probe(url: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            response = await client.get(f"{url.rstrip('/')}/health")
            return "ok" if response.status_code < 400 else "error"
    except Exception:  # noqa: BLE001
        return "down"
