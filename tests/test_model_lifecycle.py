"""Lifecycle transitions with a fake engine. No weights and no torch."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "tts_common"))
sys.path.insert(0, str(ROOT / "tests"))

os.environ["AUDIO_TTS_MODELS_ROOT"] = tempfile.mkdtemp(prefix="audio-tts-lifecycle-")
os.environ["QWEN_TTS_DEVICE"] = "cpu"
os.environ["QWEN_TTS_PRELOAD"] = "false"
os.environ["QWEN_TTS_KEEP_BOTH"] = "false"
os.environ["QWEN_TTS_MODEL"] = ""
os.environ["QWEN_TTS_CLONE_MODEL"] = ""
os.environ["F5_TTS_DEVICE"] = "cpu"
os.environ["F5_TTS_PRELOAD"] = "false"
os.environ["F5_TTS_CKPT"] = ""
os.environ["F5_TTS_VOCAB"] = ""
os.environ["RUNTIME"] = "cpu"

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from server_loader import load_server  # noqa: E402
from tts_common.lifecycle import aggregate_status, release_memory  # noqa: E402

QWEN_APP, QWEN_ENGINE, QWEN_CONFIG = load_server("qwen", ROOT / "servers" / "qwen3-tts-server")
F5_APP, F5_ENGINE, F5_CONFIG = load_server("f5", ROOT / "servers" / "f5-tts-server")


def _status(payload: dict) -> dict:
    return payload["data"][0]["status"]


def _components(payload: dict) -> dict[str, dict]:
    return {item["id"]: item["status"] for item in payload["data"][0].get("components") or []}


class AggregateTests(unittest.TestCase):
    def test_loaded_if_any_component_is_loaded(self) -> None:
        status = aggregate_status(
            [
                {"value": "loaded", "started_at": 1.0, "ready_at": 5.0, "error": None, "device": "cpu"},
                {"value": "unloaded", "started_at": None, "ready_at": None, "error": None, "device": "cpu"},
            ]
        )
        self.assertEqual(status["value"], "loaded")
        self.assertEqual(status["ready_at"], 5.0)
        self.assertIsNone(status["started_at"])
        self.assertEqual(status["device"], "cpu")

    def test_loading_and_error_priority(self) -> None:
        loading = aggregate_status(
            [
                {"value": "loading", "started_at": 3.0, "ready_at": None, "error": None, "device": "cuda:0"},
                {"value": "unloaded", "started_at": None, "ready_at": None, "error": None, "device": "cuda:0"},
            ]
        )
        self.assertEqual(loading["value"], "loading")
        self.assertEqual(loading["started_at"], 3.0)
        self.assertEqual(loading["device"], "cuda:0")
        unloading = aggregate_status(
            [
                {"value": "unloading", "started_at": 9.0, "ready_at": None, "error": None, "device": "cuda"},
                {"value": "error", "started_at": None, "ready_at": None, "error": "boom", "device": "cuda"},
            ]
        )
        self.assertEqual(unloading["value"], "unloading")
        failed = aggregate_status(
            [
                {"value": "error", "started_at": None, "ready_at": None, "error": "one", "device": "cpu"},
                {"value": "error", "started_at": None, "ready_at": None, "error": "two", "device": "cpu"},
            ]
        )
        self.assertEqual(failed["value"], "error")
        self.assertEqual(failed["error"], "one")
        mixed = aggregate_status(
            [
                {"value": "error", "started_at": None, "ready_at": None, "error": "one", "device": "cpu"},
                {"value": "unloaded", "started_at": None, "ready_at": None, "error": None, "device": "cpu"},
            ]
        )
        self.assertEqual(mixed["value"], "unloaded")

    def test_release_memory_uses_cuda_cache_only_for_cuda_device(self) -> None:
        cuda = mock.Mock()
        fake_torch = mock.Mock()
        fake_torch.cuda = cuda
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            release_memory("cpu")
            cuda.empty_cache.assert_not_called()
            release_memory("cuda:0")
            release_memory("cuda")
        self.assertEqual(cuda.empty_cache.call_count, 2)


class _ServerCase:
    app = None
    engine = None
    cfg = None
    model_id = ""

    def slots(self) -> list:
        raise NotImplementedError

    def install_loader(self, fn) -> None:
        raise NotImplementedError

    def speech_body(self) -> dict:
        raise NotImplementedError

    def setUp(self) -> None:
        self.release = threading.Event()
        self.release.set()
        self.entered = threading.Event()
        self.calls = 0
        self.client: TestClient | None = None

        def loader(*_args, **_kwargs):
            self.calls += 1
            self.entered.set()
            if not self.release.wait(5):
                raise TimeoutError("loader stayed blocked")
            return {"ok": self.calls}

        self.install_loader(loader)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.release.set()
        try:
            self._wait_idle()
            if self.client is not None:
                self.client.post(f"/v1/models/{self.model_id}/unload")
                self._wait_idle()
        finally:
            if self.cfg is not None and hasattr(self.cfg, "KEEP_BOTH"):
                self.cfg.KEEP_BOTH = False
            for slot in self.slots():
                with slot._state_lock:
                    slot._generation += 1
                    slot._weights = None
                    slot._value = "unloaded"
                    slot._started_at = None
                    slot._ready_at = None
                    slot._error = None
            if self.client is not None:
                self.client.__exit__(None, None, None)

    def _wait_idle(self, timeout: float = 5.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            busy = any(slot.status()["value"] in ("loading", "unloading") for slot in self.slots())
            if not self.engine._lock.locked() and not busy:
                return
            time.sleep(0.02)
        raise AssertionError([slot.status() for slot in self.slots()])

    def wait_value(self, value: str, timeout: float = 3.0) -> dict:
        assert self.client is not None
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            last = self.client.get("/v1/models").json()
            if _status(last)["value"] == value:
                return last
            time.sleep(0.02)
        raise AssertionError(last)

    def test_boots_unloaded_without_touching_weights(self) -> None:
        assert self.client is not None
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(health.json()["device"], "cpu")
        catalog = self.client.get("/v1/models")
        self.assertEqual(catalog.status_code, 200)
        entry = catalog.json()["data"][0]
        self.assertEqual(entry["id"], self.model_id)
        self.assertEqual(entry["status"]["value"], "unloaded")
        self.assertEqual(entry["status"]["device"], "cpu")
        self.assertIsNone(entry["status"]["error"])
        self.assertEqual(self.calls, 0)
        speech = self.client.post("/v1/audio/speech", json=self.speech_body())
        self.assertEqual(speech.status_code, 409)
        self.assertEqual(speech.json()["error"]["code"], "model_not_loaded")
        self.assertEqual(self.calls, 0)

    def test_load_then_loaded_then_idempotent(self) -> None:
        assert self.client is not None
        started = self.client.post(f"/v1/models/{self.model_id}/load", json={"device": "cuda:0"})
        self.assertEqual(started.status_code, 202)
        self.assertEqual(started.json()["model"], self.model_id)
        self.assertEqual(started.json()["state"], "loading")
        self.assertIsInstance(started.json()["started_at"], float)
        catalog = self.wait_value("loaded")
        self.assertEqual(_status(catalog)["device"], "cpu")
        self.assertIsInstance(_status(catalog)["ready_at"], float)
        again = self.client.post(f"/v1/models/{self.model_id}/load", json={"device": "cuda:1"})
        self.assertEqual(again.status_code, 200)
        self.assertEqual(again.json(), {"model": self.model_id, "state": "loaded"})
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.client.get("/v1/models").json()["data"][0]["status"]["device"], "cpu")

    def test_unload_is_idempotent(self) -> None:
        assert self.client is not None
        first = self.client.post(f"/v1/models/{self.model_id}/unload")
        second = self.client.post(f"/v1/models/{self.model_id}/unload")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), {"model": self.model_id, "state": "unloaded"})
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json(), {"model": self.model_id, "state": "unloaded"})
        self.client.post(f"/v1/models/{self.model_id}/load")
        self.wait_value("loaded")
        dropped = self.client.post(f"/v1/models/{self.model_id}/unload")
        self.assertEqual(dropped.status_code, 200)
        self.assertEqual(_status(self.client.get("/v1/models").json())["value"], "unloaded")
        self.assertEqual(self.client.post(f"/v1/models/{self.model_id}/unload").status_code, 200)
        self.assertEqual(_status(self.client.get("/v1/models").json())["device"], "cpu")

    def test_unknown_model_is_404(self) -> None:
        assert self.client is not None
        for path in (
            "/v1/models/nope/load",
            "/v1/models/nope/unload",
            "/v1/models/foo/bar/load",
        ):
            response = self.client.post(path)
            self.assertEqual(response.status_code, 404, path)
            self.assertEqual(response.json()["error"]["code"], "model_not_found")

    def test_second_load_while_loading_is_409(self) -> None:
        assert self.client is not None
        self.release.clear()
        self.entered.clear()
        started = self.client.post(f"/v1/models/{self.model_id}/load")
        self.assertEqual(started.status_code, 202)
        self.assertTrue(self.entered.wait(2))
        again = self.client.post(f"/v1/models/{self.model_id}/load", json={"device": "cuda:0"})
        self.assertEqual(again.status_code, 409)
        self.assertEqual(again.json()["error"]["code"], "already_loading")
        speech = self.client.post("/v1/audio/speech", json=self.speech_body())
        self.assertEqual(speech.status_code, 409)
        self.assertEqual(speech.json()["error"]["code"], "model_not_loaded")
        self.assertEqual(_status(self.client.get("/v1/models").json())["device"], "cpu")
        self.release.set()
        self.wait_value("loaded")

    def test_unload_waits_for_inference_lock(self) -> None:
        assert self.client is not None
        self.client.post(f"/v1/models/{self.model_id}/load")
        self.wait_value("loaded")
        held = threading.Event()
        let_go = threading.Event()

        def hold() -> None:
            with self.engine._lock:
                held.set()
                let_go.wait(5)

        worker = threading.Thread(target=hold)
        worker.start()
        self.assertTrue(held.wait(2))
        try:
            response = self.client.post(f"/v1/models/{self.model_id}/unload")
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()["state"], "unloading")
            again = self.client.post(f"/v1/models/{self.model_id}/unload")
            self.assertEqual(again.status_code, 202)
            self.assertEqual(_status(self.client.get("/v1/models").json())["value"], "unloading")
        finally:
            let_go.set()
            worker.join(5)
        self.wait_value("unloaded")
        self.assertFalse(any(slot.holding_weights() for slot in self.slots()))

    def test_unload_during_load_does_not_finish_loaded(self) -> None:
        assert self.client is not None
        self.release.clear()
        self.entered.clear()
        self.client.post(f"/v1/models/{self.model_id}/load")
        self.assertTrue(self.entered.wait(2))
        unloading = self.client.post(f"/v1/models/{self.model_id}/unload")
        self.assertEqual(unloading.status_code, 202)
        self.release.set()
        self.wait_value("unloaded")
        self.assertEqual(self.calls, 1)


class QwenLifecycleTests(_ServerCase, unittest.TestCase):
    app = QWEN_APP
    engine = QWEN_ENGINE
    cfg = QWEN_CONFIG
    model_id = "qwen3-tts-custom"

    def slots(self) -> list:
        return [self.engine.custom_slot, self.engine.clone_slot, self.engine.design_slot]

    def install_loader(self, fn) -> None:
        self.engine._from_pretrained = fn

    def speech_body(self) -> dict:
        return {"model": "qwen3-tts-custom", "input": "Привет", "voice": "dylan"}

    def _models(self) -> dict[str, dict]:
        assert self.client is not None
        return {item["id"]: item for item in self.client.get("/v1/models").json()["data"]}

    def test_load_and_unload_touch_only_that_checkpoint(self) -> None:
        assert self.client is not None
        parent = self.client.post("/v1/models/qwen3-tts/load")
        self.assertEqual(parent.status_code, 404)
        self.client.post("/v1/models/qwen3-tts-custom/load")
        self.wait_value("loaded")
        models = self._models()
        self.assertEqual(
            set(models),
            {"qwen3-tts-custom", "qwen3-tts-clone", "qwen3-tts-design"},
        )
        self.assertNotIn("components", models["qwen3-tts-custom"])
        self.assertNotIn("components", models["qwen3-tts-design"])
        self.assertEqual(models["qwen3-tts-custom"]["status"]["value"], "loaded")
        self.assertEqual(models["qwen3-tts-custom"]["owned_by"], "qwen3-tts-server")
        self.assertEqual(models["qwen3-tts-design"]["name"], "Qwen3 Voice Design")
        self.assertEqual(models["qwen3-tts-design"]["owned_by"], "qwen3-tts-server")
        self.assertEqual(models["qwen3-tts-clone"]["status"]["value"], "unloaded")
        self.assertEqual(models["qwen3-tts-design"]["status"]["value"], "unloaded")
        self.assertEqual(self.calls, 1)
        self.cfg.KEEP_BOTH = False
        self.client.post("/v1/models/qwen3-tts-clone/load")
        deadline = time.time() + 3
        while time.time() < deadline:
            models = self._models()
            custom = models["qwen3-tts-custom"]["status"]["value"]
            clone = models["qwen3-tts-clone"]["status"]["value"]
            if custom == "loaded" and clone == "loaded":
                break
            time.sleep(0.02)
        else:
            raise AssertionError(self._models())
        self.assertEqual(self.calls, 2)
        dropped = self.client.post("/v1/models/qwen3-tts-custom/unload")
        self.assertEqual(dropped.status_code, 200)
        models = self._models()
        self.assertEqual(models["qwen3-tts-custom"]["status"]["value"], "unloaded")
        self.assertEqual(models["qwen3-tts-clone"]["status"]["value"], "loaded")
        self.assertEqual(models["qwen3-tts-design"]["status"]["value"], "unloaded")

    def test_design_load_leaves_the_other_checkpoints(self) -> None:
        assert self.client is not None
        self.client.post("/v1/models/qwen3-tts-custom/load")
        self.wait_value("loaded")
        self.client.post("/v1/models/qwen3-tts-design/load")
        deadline = time.time() + 3
        while time.time() < deadline:
            models = self._models()
            if models["qwen3-tts-design"]["status"]["value"] == "loaded":
                break
            time.sleep(0.02)
        else:
            raise AssertionError(self._models())
        models = self._models()
        self.assertEqual(models["qwen3-tts-custom"]["status"]["value"], "loaded")
        self.assertEqual(models["qwen3-tts-clone"]["status"]["value"], "unloaded")
        self.assertEqual(self.calls, 2)
        dropped = self.client.post("/v1/models/qwen3-tts-design/unload")
        self.assertEqual(dropped.status_code, 200)
        models = self._models()
        self.assertEqual(models["qwen3-tts-design"]["status"]["value"], "unloaded")
        self.assertEqual(models["qwen3-tts-custom"]["status"]["value"], "loaded")

    def test_unloaded_design_speech_is_409(self) -> None:
        assert self.client is not None
        speech = self.client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts-design",
                "input": "Привет",
                "language": "Russian",
                "instruct": "тёплый низкий голос",
            },
        )
        self.assertEqual(speech.status_code, 409)
        self.assertIn("не загружена", speech.json()["error"]["message"])
        self.assertEqual(self.calls, 0)

    def test_design_speech_calls_generate_voice_design(self) -> None:
        assert self.client is not None

        class Fake:
            kwargs: dict | None = None

            def generate_voice_design(self, **kwargs):
                Fake.kwargs = kwargs
                return [np.zeros(240, dtype=np.float32)], 24000

        self.install_loader(lambda *_args, **_kwargs: Fake())
        self.client.post("/v1/models/qwen3-tts-design/load")
        deadline = time.time() + 3
        while time.time() < deadline:
            if self._models()["qwen3-tts-design"]["status"]["value"] == "loaded":
                break
            time.sleep(0.02)
        else:
            raise AssertionError(self._models())
        speech = self.client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts-design",
                "input": "Привет",
                "language": "Russian",
                "instruct": "тёплый низкий голос",
            },
        )
        self.assertEqual(speech.status_code, 200, speech.text)
        self.assertTrue(speech.content.startswith(b"RIFF"))
        assert Fake.kwargs is not None
        self.assertEqual(Fake.kwargs["text"], "Привет")
        self.assertEqual(Fake.kwargs["instruct"], "тёплый низкий голос")
        self.assertEqual(Fake.kwargs["language"], "Russian")
        self.assertTrue(Fake.kwargs["non_streaming_mode"])
        self.assertTrue(Fake.kwargs["do_sample"])
        self.assertNotIn("speaker", Fake.kwargs)

    def test_unloaded_clone_speech_is_409(self) -> None:
        assert self.client is not None
        speech = self.client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts-clone",
                "input": "Привет",
                "input_references": [{"data": "aGk="}],
            },
        )
        self.assertEqual(speech.status_code, 409)
        self.assertIn("не загружена", speech.json()["error"]["message"])
        self.assertEqual(self.calls, 0)

    def test_loaded_speech_does_not_reload(self) -> None:
        assert self.client is not None
        loads = {"n": 0}

        class Fake:
            calls = 0

            def generate_custom_voice(self, **_kwargs):
                Fake.calls += 1
                return [np.zeros(240, dtype=np.float32)], 24000

        def loader(*_args, **_kwargs):
            loads["n"] += 1
            return Fake()

        self.install_loader(loader)
        self.client.post("/v1/models/qwen3-tts-custom/load")
        self.wait_value("loaded")
        for _ in range(2):
            speech = self.client.post("/v1/audio/speech", json=self.speech_body())
            self.assertEqual(speech.status_code, 200)
            self.assertTrue(speech.content.startswith(b"RIFF"))
        self.assertEqual(loads["n"], 1)
        self.assertEqual(Fake.calls, 2)


class F5LifecycleTests(_ServerCase, unittest.TestCase):
    app = F5_APP
    engine = F5_ENGINE
    cfg = F5_CONFIG
    model_id = "f5-tts"

    def slots(self) -> list:
        return [self.engine.slot]

    def install_loader(self, fn) -> None:
        self.engine._build_model = fn

    def speech_body(self) -> dict:
        return {"input": "Привет", "input_references": [{"data": "aGk=", "ref_text": "раз"}]}

    def test_catalog_identity(self) -> None:
        assert self.client is not None
        entry = self.client.get("/v1/models").json()["data"][0]
        self.assertEqual(entry["owned_by"], "f5-tts-server")
        self.assertEqual(entry["name"], "F5-TTS")
        self.assertEqual(entry["components"][0]["id"], "f5-tts")
        self.assertEqual(entry["components"][0]["status"]["device"], "cpu")
        self.assertFalse(self.client.get("/health").json()["loaded"])

    def test_loaded_speech_does_not_reload(self) -> None:
        assert self.client is not None
        loads = {"n": 0}

        class Fake:
            calls = 0

            def infer(self, **_kwargs):
                Fake.calls += 1
                return np.zeros(240, dtype=np.float32), 24000, None

        def loader(*_args, **_kwargs):
            loads["n"] += 1
            return Fake()

        self.install_loader(loader)
        self.client.post("/v1/models/f5-tts/load")
        self.wait_value("loaded")
        speech = self.client.post("/v1/audio/speech", json=self.speech_body())
        self.assertEqual(speech.status_code, 200, speech.text)
        self.assertTrue(speech.content.startswith(b"RIFF"))
        self.assertEqual(loads["n"], 1)
        self.assertEqual(Fake.calls, 1)


if __name__ == "__main__":
    unittest.main()
