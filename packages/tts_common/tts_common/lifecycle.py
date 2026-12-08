"""In-process weight lifecycle for TTS model servers.

Load and unload move weights inside the process that is already running.
The device string is fixed at startup (cpu or cuda / cuda:0). Request bodies
cannot change it.

Lock order: the shared inference lock, then a slot's state lock. Never take
the inference lock while holding a state lock.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from typing import Any, Callable

from tts_common.errors import error_body

log = logging.getLogger("tts.lifecycle")

VALUES = ("unloaded", "loading", "loaded", "unloading", "error")

QWEN_MODEL_ID = "qwen3-tts"
QWEN_CUSTOM_ID = "qwen3-tts-custom"
QWEN_CLONE_ID = "qwen3-tts-clone"
F5_MODEL_ID = "f5-tts"

Loader = Callable[[], Any]


class ModelNotLoaded(RuntimeError):
    """Speech was asked to run before weights were loaded."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        super().__init__(f"Model is not loaded: {model_id}")


def cuda_reserved_mb() -> float | None:
    """MiB this process still holds on the GPU.

    None until CUDA has actually been initialized, so an idle container
    does not claim a slice. The number is torch's reserved pool
    (weights and the context), not a guess from the driver total.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    try:
        if not torch.cuda.is_initialized():
            return None
        total = 0
        for index in range(torch.cuda.device_count()):
            total += int(torch.cuda.memory_reserved(index))
    except Exception:  # noqa: BLE001
        return None
    if total <= 0:
        return 0.0
    return round(total / (1024 * 1024), 1)


def release_memory(device: str) -> None:
    """Drop cyclic refs. CUDA cache is freed only for a cuda device string."""
    gc.collect()
    if not str(device).startswith("cuda"):
        return
    import torch

    torch.cuda.empty_cache()


def error_status(message: str, *, device: str | None = None) -> dict[str, Any]:
    return {
        "value": "error",
        "started_at": None,
        "ready_at": None,
        "error": message,
        "device": device,
    }


def _stamp(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def aggregate_status(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Composite status. `loaded` if any component is loaded (the model can run).

    Otherwise: `loading` if any component is loading, else `unloading` if any
    is unloading, else `error` only when every component is in error.
    `started_at` / `ready_at` come from the youngest component in that state.
    """
    values = [part.get("value") for part in parts]
    if any(value == "loaded" for value in values):
        chosen = "loaded"
    elif any(value == "loading" for value in values):
        chosen = "loading"
    elif any(value == "unloading" for value in values):
        chosen = "unloading"
    elif parts and all(value == "error" for value in values):
        chosen = "error"
    else:
        chosen = "unloaded"

    def latest(key: str, pred: Callable[[dict[str, Any]], bool]) -> float | None:
        stamps = [_stamp(part.get(key)) for part in parts if pred(part)]
        stamps = [stamp for stamp in stamps if stamp is not None]
        return max(stamps) if stamps else None

    started_at = None
    ready_at = None
    error = None
    if chosen == "loaded":
        ready_at = latest("ready_at", lambda part: part.get("value") == "loaded")
    elif chosen in ("loading", "unloading"):
        started_at = latest("started_at", lambda part: part.get("value") == chosen)
    elif chosen == "error":
        for part in parts:
            if isinstance(part.get("error"), str) and part.get("error"):
                error = part["error"]
                break

    device = None
    for part in parts:
        raw = part.get("device")
        if isinstance(raw, str) and raw.strip():
            device = raw
            break
    return {
        "value": chosen,
        "started_at": started_at,
        "ready_at": ready_at,
        "error": error,
        "device": device,
    }


class WeightSlot:
    """One weight set. `infer_lock` is the same lock speech holds."""

    def __init__(self, component_id: str, device: str, infer_lock: threading.Lock, loader: Loader) -> None:
        self.component_id = component_id
        self.device = device
        self._infer_lock = infer_lock
        self._loader = loader
        self._state_lock = threading.Lock()
        self._weights: Any = None
        self._generation = 0
        self._value = "unloaded"
        self._started_at: float | None = None
        self._ready_at: float | None = None
        self._error: str | None = None

    def set_device(self, device: str) -> None:
        with self._state_lock:
            self.device = device

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "value": self._value,
                "started_at": self._started_at,
                "ready_at": self._ready_at,
                "error": self._error,
                "device": self.device,
            }

    def is_loaded(self) -> bool:
        with self._state_lock:
            return self._value == "loaded" and self._weights is not None

    def holding_weights(self) -> bool:
        with self._state_lock:
            return self._weights is not None

    def require(self) -> Any:
        """Return weights. Caller holds `infer_lock`. Raises if not loaded."""
        with self._state_lock:
            if self._value != "loaded" or self._weights is None:
                raise ModelNotLoaded(self.component_id)
            return self._weights

    def raise_if_not_loaded(self) -> None:
        """Fail fast without taking the inference lock."""
        if not self.is_loaded():
            raise ModelNotLoaded(self.component_id)

    def request_load(self, *, model_id: str | None = None) -> tuple[int, dict[str, Any]]:
        mid = model_id or self.component_id
        with self._state_lock:
            if self._value == "loaded" and self._weights is not None:
                return 200, {"model": mid, "state": "loaded"}
            if self._value == "loading":
                return 409, error_body(
                    f"Model is already loading: {mid}",
                    code="already_loading",
                )
            self._generation += 1
            gen = self._generation
            now = time.time()
            self._value = "loading"
            self._started_at = now
            self._ready_at = None
            self._error = None
        threading.Thread(
            target=self._run_load,
            args=(gen,),
            name=f"load-{self.component_id}",
            daemon=True,
        ).start()
        return 202, {"model": mid, "state": "loading", "started_at": now}

    def request_unload(self, *, model_id: str | None = None) -> tuple[int, dict[str, Any]]:
        mid = model_id or self.component_id
        with self._state_lock:
            if self._value == "unloaded" and self._weights is None:
                return 200, {"model": mid, "state": "unloaded"}
            if self._value == "unloading":
                return 202, {"model": mid, "state": "unloading"}
            if self._value == "error" and self._weights is None:
                self._value = "unloaded"
                self._started_at = None
                self._ready_at = None
                self._error = None
                return 200, {"model": mid, "state": "unloaded"}
            self._generation += 1
            gen = self._generation
            self._value = "unloading"
            self._started_at = time.time()
            self._error = None
        acquired = self._infer_lock.acquire(blocking=False)
        if not acquired:
            threading.Thread(
                target=self._run_unload,
                args=(gen,),
                name=f"unload-{self.component_id}",
                daemon=True,
            ).start()
            return 202, {"model": mid, "state": "unloading"}
        try:
            outcome = self._drop_holding_infer_lock(gen)
        finally:
            self._infer_lock.release()
        if outcome == "unloaded":
            return 200, {"model": mid, "state": "unloaded"}
        if outcome == "error":
            message = self.status().get("error") or "unload failed"
            return 500, error_body(str(message), code="backend_unavailable", err_type="server_error")
        return 202, {"model": mid, "state": "unloading"}

    def load_blocking(self, *, model_id: str | None = None, timeout: float = 3600) -> None:
        """Startup preload. Blocks until loaded or raises."""
        code, body = self.request_load(model_id=model_id)
        if code == 200:
            return
        if code >= 400:
            raise RuntimeError(str(body))
        deadline = time.time() + timeout
        while time.time() < deadline:
            snap = self.status()
            if snap["value"] == "loaded":
                return
            if snap["value"] == "error":
                raise RuntimeError(snap["error"] or f"{self.component_id} load failed")
            time.sleep(0.05)
        raise TimeoutError(f"{self.component_id} load timed out")

    def evict(self) -> None:
        """Drop weights and cancel an in-flight load. Caller holds `infer_lock`."""
        self._weights = None
        with self._state_lock:
            self._generation += 1
            self._value = "unloaded"
            self._started_at = None
            self._ready_at = None
            self._error = None
        release_memory(self.device)

    def idle_unloaded(self) -> bool:
        with self._state_lock:
            return self._value == "unloaded" and self._weights is None

    def _run_load(self, gen: int) -> None:
        try:
            with self._infer_lock:
                with self._state_lock:
                    if gen != self._generation:
                        return
                try:
                    weights = self._loader()
                except Exception as exc:  # noqa: BLE001
                    log.exception("load failed for %s", self.component_id)
                    with self._state_lock:
                        if gen == self._generation:
                            self._weights = None
                            self._value = "error"
                            self._error = str(exc)
                            self._started_at = None
                            self._ready_at = None
                    return
                if weights is None:
                    with self._state_lock:
                        if gen == self._generation:
                            self._value = "error"
                            self._error = "loader returned no weights"
                            self._started_at = None
                    return
                with self._state_lock:
                    if gen != self._generation:
                        weights = None
                        release_memory(self.device)
                        return
                    self._weights = weights
                    self._value = "loaded"
                    self._ready_at = time.time()
                    self._started_at = None
                    self._error = None
        except Exception as exc:  # noqa: BLE001
            log.exception("load crashed for %s", self.component_id)
            with self._state_lock:
                if gen == self._generation:
                    self._value = "error"
                    self._error = str(exc)
                    self._started_at = None

    def _run_unload(self, gen: int) -> None:
        try:
            with self._infer_lock:
                with self._state_lock:
                    if gen != self._generation:
                        return
                self._drop_holding_infer_lock(gen)
        except Exception as exc:  # noqa: BLE001
            log.exception("unload failed for %s", self.component_id)
            with self._state_lock:
                if gen == self._generation:
                    self._value = "error"
                    self._error = str(exc)
                    self._started_at = None

    def _drop_holding_infer_lock(self, gen: int) -> str:
        """Caller holds `infer_lock`. Returns unloaded, error, or superseded."""
        try:
            self._weights = None
            release_memory(self.device)
        except Exception as exc:  # noqa: BLE001
            log.exception("release failed for %s", self.component_id)
            with self._state_lock:
                if gen != self._generation:
                    return "superseded"
                self._value = "error"
                self._error = str(exc)
                self._started_at = None
            return "error"
        with self._state_lock:
            if gen != self._generation:
                return "superseded"
            self._value = "unloaded"
            self._started_at = None
            self._ready_at = None
            self._error = None
        return "unloaded"


def unload_many(slots: list[WeightSlot], public_id: str) -> tuple[int, dict[str, Any]]:
    """Unload every slot. 202 if any of them must wait for in-flight speech."""
    waiting = False
    for slot in slots:
        code, body = slot.request_unload()
        if code >= 400:
            return code, body
        if code == 202:
            waiting = True
    if waiting:
        return 202, {"model": public_id, "state": "unloading"}
    return 200, {"model": public_id, "state": "unloaded"}
