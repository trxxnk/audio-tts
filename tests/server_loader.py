"""Import a model server's `app` package without clobbering the gateway's."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "packages" / "tts_common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

_CACHE: dict[str, tuple[Any, Any, Any, dict[str, Any]]] = {}


def _app_modules() -> dict[str, Any]:
    return {name: sys.modules[name] for name in list(sys.modules) if name == "app" or name.startswith("app.")}


def load_server(key: str, server_dir: Path) -> tuple[Any, Any, Any]:
    """Return (fastapi_app, engine, config) for one model server.

    Env that config reads at import (PRELOAD, DEVICE) must already be set.
    """
    cached = _CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1], cached[2]

    saved = _app_modules()
    for name in saved:
        del sys.modules[name]
    server_path = str(server_dir)
    sys.path.insert(0, server_path)
    loaded: tuple[Any, Any, Any, dict[str, Any]] | None = None
    try:
        import app.config
        import app.engine
        import app.main

        loaded = (app.main.app, app.engine.engine, app.config, _app_modules())
    finally:
        for name in list(sys.modules):
            if name == "app" or name.startswith("app."):
                sys.modules.pop(name, None)
        sys.modules.update(saved)
        try:
            sys.path.remove(server_path)
        except ValueError:
            pass
    if loaded is None:
        raise RuntimeError(f"failed to import {key}")
    _CACHE[key] = loaded
    return loaded[0], loaded[1], loaded[2]
