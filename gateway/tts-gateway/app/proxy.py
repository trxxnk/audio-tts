from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import quote

import httpx
from fastapi.responses import JSONResponse, Response

from app import config
from app.catalog import MODELS, public_model
from tts_common.errors import api_error, error_body
from tts_common.lifecycle import aggregate_status, error_status

_STATUS_VALUES = {"unloaded", "loading", "loaded", "unloading", "error"}
# Docker Desktop DNS on Windows often needs longer than a few hundred
# milliseconds. A 0.4s connect budget turns a live server into
# "Backend unavailable" with an empty ConnectTimeout.
CATALOG_TIMEOUT = httpx.Timeout(5.0, connect=2.0)
LIFECYCLE_TIMEOUT = httpx.Timeout(30.0, connect=2.0)


def backend_url(model: dict[str, Any]) -> str:
    backend = model.get("backend")
    if backend == "qwen":
        return config.QWEN_URL
    if backend == "f5":
        return config.F5_URL
    raise ValueError(f"unknown backend {backend}")


def _component_ids(model: dict[str, Any]) -> list[str]:
    life = model.get("lifecycle") or {}
    raw = life.get("components")
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if isinstance(item, str) and item]


def load_ids(model: dict[str, Any]) -> list[str]:
    """Public load hits the default component. A plain model loads itself."""
    life = model.get("lifecycle") or {}
    default = life.get("default_component")
    if isinstance(default, str) and default:
        return [default]
    return [str(model["id"])]


def unload_ids(model: dict[str, Any]) -> list[str]:
    """Public unload drops every component. A plain model unloads itself."""
    comps = _component_ids(model)
    return comps or [str(model["id"])]


def _stamp(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def normalize_status(raw: Any, *, missing: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.get("value") not in _STATUS_VALUES:
        return error_status(missing)
    device = raw.get("device")
    if not isinstance(device, str) or not device.strip():
        device = None
    error = raw.get("error")
    if error is not None and not isinstance(error, str):
        error = None
    return {
        "value": raw["value"],
        "started_at": _stamp(raw.get("started_at")),
        "ready_at": _stamp(raw.get("ready_at")),
        "error": error,
        "device": device,
    }


def index_upstream(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        found[str(item["id"])] = item
        for comp in item.get("components") or []:
            if isinstance(comp, dict) and comp.get("id"):
                found.setdefault(str(comp["id"]), comp)
    return found


def with_runtime_status(
    model: dict[str, Any],
    items: list[dict[str, Any]] | None,
    error: str | None,
) -> dict[str, Any]:
    """Catalog entry plus upstream status. Composites are aggregated here."""
    item = public_model(model)
    comps = _component_ids(model)
    if error:
        status = error_status(error)
        item["status"] = status
        if comps:
            item["components"] = [{"id": cid, "status": dict(status)} for cid in comps]
        return item

    indexed = index_upstream(items or [])
    if comps:
        views: list[dict[str, Any]] = []
        missing = False
        for cid in comps:
            raw = indexed.get(cid)
            if raw is None:
                missing = True
                views.append({"id": cid, "status": error_status(f"Upstream did not report {cid}")})
                continue
            views.append(
                {
                    "id": cid,
                    "status": normalize_status(raw.get("status"), missing=f"Upstream did not report {cid}"),
                }
            )
        if missing:
            parent = indexed.get(str(model["id"]))
            parent_status = parent.get("status") if isinstance(parent, dict) else None
            if isinstance(parent_status, dict) and parent_status.get("value") in _STATUS_VALUES:
                item["status"] = normalize_status(parent_status, missing=f"Upstream did not report {model['id']}")
            else:
                item["status"] = aggregate_status([view["status"] for view in views])
        else:
            item["status"] = aggregate_status([view["status"] for view in views])
        item["components"] = views
        return item

    raw = indexed.get(str(model["id"]))
    item["status"] = normalize_status(
        raw.get("status") if isinstance(raw, dict) else None,
        missing=f"Upstream did not report {model['id']}",
    )
    if isinstance(raw, dict) and isinstance(raw.get("components"), list):
        item["components"] = raw["components"]
    return item


def _catalog_get(url: str) -> httpx.Response:
    # Sync client: AsyncClient on uvloop in this image connect-times-out
    # against Docker DNS even when a plain socket connects immediately.
    with httpx.Client(timeout=CATALOG_TIMEOUT, trust_env=False) as client:
        return client.get(url)


async def fetch_upstream_models(base: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    url = f"{base.rstrip('/')}/v1/models"
    try:
        response = await asyncio.to_thread(_catalog_get, url)
    except httpx.RequestError as exc:
        detail = str(exc).strip() or type(exc).__name__
        return None, f"Backend unavailable ({base}): {detail}"
    if response.status_code >= 400:
        return None, f"Upstream {response.status_code}: {response.text[:400]}"
    try:
        body = response.json()
    except Exception:  # noqa: BLE001
        return None, "Upstream /v1/models response is not JSON"
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        return None, "Upstream /v1/models has no data list"
    return [entry for entry in data if isinstance(entry, dict)], None


async def decorate_all() -> list[dict[str, Any]]:
    bases: list[str] = []
    for model in MODELS:
        base = backend_url(model)
        if base not in bases:
            bases.append(base)
    fetched = await asyncio.gather(*(fetch_upstream_models(base) for base in bases))
    by_base = dict(zip(bases, fetched))
    out: list[dict[str, Any]] = []
    for model in MODELS:
        items, error = by_base[backend_url(model)]
        out.append(with_runtime_status(model, items, error))
    return out


async def decorate_one(model: dict[str, Any]) -> dict[str, Any]:
    items, error = await fetch_upstream_models(backend_url(model))
    return with_runtime_status(model, items, error)


async def post_model_action(base: str, model_id: str, action: str) -> tuple[int, Any]:
    """POST with an empty body. Device is not forwarded."""
    url = f"{base.rstrip('/')}/v1/models/{quote(model_id, safe='')}/{action}"
    try:
        async with httpx.AsyncClient(timeout=LIFECYCLE_TIMEOUT, trust_env=False) as client:
            response = await client.post(url)
    except httpx.RequestError as exc:
        return 503, error_body(
            f"Backend unavailable ({base}): {exc}",
            code="backend_unavailable",
            err_type="server_error",
        )
    try:
        body = response.json()
    except Exception:  # noqa: BLE001
        if response.status_code >= 400:
            return response.status_code, error_body(
                f"Upstream {response.status_code}: {response.text[:400]}",
                code="backend_unavailable",
                err_type="server_error",
            )
        return response.status_code, {"model": model_id, "state": action}
    return response.status_code, body


async def proxy_lifecycle(model: dict[str, Any], action: str) -> JSONResponse:
    base = backend_url(model)
    ids = load_ids(model) if action == "load" else unload_ids(model)
    if len(ids) == 1:
        code, body = await post_model_action(base, ids[0], action)
        return JSONResponse(status_code=code, content=body)
    results = await asyncio.gather(*(post_model_action(base, mid, action) for mid in ids))
    for code, body in results:
        if code >= 400:
            return JSONResponse(status_code=code, content=body if isinstance(body, (dict, list)) else {"error": body})
    if any(code == 202 for code, _body in results):
        state = "loading" if action == "load" else "unloading"
        return JSONResponse(status_code=202, content={"model": model["id"], "state": state})
    state = "loaded" if action == "load" else "unloaded"
    return JSONResponse(status_code=200, content={"model": model["id"], "state": state})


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
