from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "tts_common"))
sys.path.insert(0, str(ROOT / "gateway" / "tts-gateway"))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import config  # noqa: E402
from app.catalog import get_model  # noqa: E402
from app.main import app  # noqa: E402
from app.proxy import load_ids, unload_ids, with_runtime_status  # noqa: E402
from app.validate import validate_speech  # noqa: E402
from tts_common.audio import atempo_filter, encode_speech  # noqa: E402

import numpy as np  # noqa: E402

config.STRICT = True
# Unit tests must not call the native servers already bound to 9510/9511.
config.QWEN_URL = "http://127.0.0.1:59991"
config.F5_URL = "http://127.0.0.1:59992"


def _qwen() -> dict:
    model = get_model("qwen3-tts-custom")
    assert model is not None
    return model


def _clone() -> dict:
    model = get_model("qwen3-tts-clone")
    assert model is not None
    return model


def _design() -> dict:
    model = get_model("qwen3-tts-design")
    assert model is not None
    return model


def _f5() -> dict:
    model = get_model("f5-tts")
    assert model is not None
    return model


def _error(model: dict, body: dict) -> HTTPException:
    try:
        validate_speech(model, body)
    except HTTPException as exc:
        return exc
    raise AssertionError("expected HTTPException")


class CatalogTests(unittest.TestCase):
    def test_public_catalog_hides_backend(self) -> None:
        client = TestClient(app)
        response = client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        ids = [item["id"] for item in response.json()["data"]]
        self.assertEqual(ids, ["qwen3-tts-custom", "qwen3-tts-clone", "qwen3-tts-design", "f5-tts"])
        for item in response.json()["data"]:
            self.assertNotIn("components", item)
        for item in response.json()["data"]:
            self.assertNotIn("backend", item)
            self.assertNotIn("lifecycle", item)

    def test_unknown_model(self) -> None:
        client = TestClient(app)
        response = client.post("/v1/audio/speech", json={"model": "piper-demo", "input": "hi", "voice": "dylan"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "model_not_found")


class ValidateTests(unittest.TestCase):
    def test_qwen_requires_voice_without_reference(self) -> None:
        exc = _error(_qwen(), {"input": "Привет"})
        self.assertEqual(exc.detail["code"], "missing_parameter")
        self.assertEqual(exc.detail["param"], "voice")

    def test_qwen_preset_ok(self) -> None:
        payload = validate_speech(_qwen(), {"input": "Привет", "voice": "Dylan", "language": "russian"})
        self.assertEqual(payload["voice"], "dylan")
        self.assertEqual(payload["language"], "Russian")
        self.assertEqual(payload["response_format"], "wav")

    def test_qwen_custom_rejects_reference(self) -> None:
        exc = _error(
            _qwen(),
            {
                "input": "Привет",
                "voice": "dylan",
                "input_references": [{"type": "audio", "data": "aGk="}],
            },
        )
        self.assertEqual(exc.detail["code"], "unsupported_parameter")
        self.assertEqual(exc.detail["param"], "input_references")

    def test_qwen_clone_requires_reference_and_allows_empty_text(self) -> None:
        missing = _error(_clone(), {"input": "Привет"})
        self.assertEqual(missing.detail["param"], "input_references")
        voice = _error(
            _clone(),
            {
                "input": "Привет",
                "voice": "dylan",
                "input_references": [{"data": "aGk="}],
            },
        )
        self.assertEqual(voice.detail["param"], "voice")
        payload = validate_speech(
            _clone(),
            {"input": "Привет", "input_references": [{"data": "aGk=", "format": "wav"}]},
        )
        self.assertIsNone(payload["input_references"][0]["ref_text"])
        self.assertNotIn("voice", payload)

    def test_qwen_design_requires_instruct_and_rejects_voice_and_reference(self) -> None:
        missing = _error(_design(), {"input": "Привет"})
        self.assertEqual(missing.detail["code"], "missing_parameter")
        self.assertEqual(missing.detail["param"], "instruct")
        voice = _error(
            _design(),
            {"input": "Привет", "instruct": "тёплый низкий голос", "voice": "dylan"},
        )
        self.assertEqual(voice.detail["param"], "voice")
        reference = _error(
            _design(),
            {
                "input": "Привет",
                "instruct": "тёплый низкий голос",
                "input_references": [{"data": "aGk="}],
            },
        )
        self.assertEqual(reference.detail["param"], "input_references")
        preset = _error(
            _design(),
            {"input": "Привет", "instruct": "тёплый низкий голос", "instructions": "calm"},
        )
        self.assertEqual(preset.detail["param"], "instructions")
        payload = validate_speech(
            _design(),
            {"input": "Привет", "language": "russian", "instruct": "тёплый низкий голос"},
        )
        self.assertEqual(payload["instruct"], "тёплый низкий голос")
        self.assertEqual(payload["language"], "Russian")
        self.assertNotIn("voice", payload)
        self.assertNotIn("instructions", payload)
        self.assertNotIn("input_references", payload)
        entry = _design()
        self.assertEqual(entry["owned_by"], "qwen3-tts-server")
        self.assertEqual(entry["name"], "Qwen3 Voice Design")
        self.assertNotIn("components", entry)

    def test_f5_requires_reference_and_text(self) -> None:
        missing = _error(_f5(), {"input": "Привет"})
        self.assertEqual(missing.detail["param"], "input_references")
        no_text = _error(
            _f5(),
            {"input": "Привет", "input_references": [{"type": "audio", "data": "aGk="}]},
        )
        self.assertEqual(no_text.detail["param"], "input_references[0].ref_text")

    def test_f5_rejects_voice_and_mp3(self) -> None:
        voice = _error(
            _f5(),
            {
                "input": "Привет",
                "voice": "dylan",
                "input_references": [{"data": "aGk=", "ref_text": "раз"}],
            },
        )
        self.assertEqual(voice.detail["param"], "voice")
        fmt = _error(
            _f5(),
            {
                "input": "Привет",
                "response_format": "mp3",
                "input_references": [{"data": "aGk=", "ref_text": "раз"}],
            },
        )
        self.assertEqual(fmt.detail["param"], "response_format")

    def test_speed_range(self) -> None:
        exc = _error(_qwen(), {"input": "Привет", "voice": "dylan", "speed": 9})
        self.assertEqual(exc.detail["param"], "speed")

    def test_upstream_down_is_structured(self) -> None:
        client = TestClient(app)
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts-custom", "input": "Привет", "voice": "dylan"},
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "backend_unavailable")


class AudioTests(unittest.TestCase):
    def test_atempo_chain_stays_in_range(self) -> None:
        self.assertEqual(atempo_filter(4.0), "atempo=2.0,atempo=2.00000")
        self.assertTrue(atempo_filter(0.25).startswith("atempo=0.5,atempo=0.5"))

    def test_wav_header(self) -> None:
        wav = np.sin(np.linspace(0, 20, 2400, dtype=np.float32)) * 0.2
        payload, media, duration = encode_speech(wav, 24000, "wav", 1.0)
        self.assertEqual(media, "audio/wav")
        self.assertTrue(payload.startswith(b"RIFF"))
        self.assertGreater(duration, 0.05)


class _JsonResponse:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = ""
        self.content = b""
        self.headers: dict[str, str] = {}

    def json(self) -> dict:
        return self._payload


class LifecycleGatewayTests(unittest.TestCase):
    def test_each_qwen_id_loads_only_itself(self) -> None:
        custom = get_model("qwen3-tts-custom")
        clone = get_model("qwen3-tts-clone")
        design = get_model("qwen3-tts-design")
        f5 = get_model("f5-tts")
        assert custom is not None and clone is not None and design is not None and f5 is not None
        self.assertEqual(load_ids(custom), ["qwen3-tts-custom"])
        self.assertEqual(unload_ids(custom), ["qwen3-tts-custom"])
        self.assertEqual(load_ids(clone), ["qwen3-tts-clone"])
        self.assertEqual(unload_ids(clone), ["qwen3-tts-clone"])
        self.assertEqual(load_ids(design), ["qwen3-tts-design"])
        self.assertEqual(unload_ids(design), ["qwen3-tts-design"])
        self.assertEqual(load_ids(f5), ["f5-tts"])

        view = with_runtime_status(
            custom,
            [
                {
                    "id": "qwen3-tts-custom",
                    "status": {
                        "value": "loaded",
                        "started_at": None,
                        "ready_at": 10.0,
                        "error": None,
                        "device": "cuda:0",
                    },
                }
            ],
            None,
        )
        self.assertEqual(view["status"]["value"], "loaded")
        self.assertEqual(view["status"]["device"], "cuda:0")
        self.assertEqual(view["status"]["ready_at"], 10.0)
        self.assertNotIn("backend", view)
        self.assertNotIn("lifecycle", view)
        self.assertNotIn("components", view)
        self.assertEqual(view["owned_by"], "qwen3-tts-server")

        down = with_runtime_status(custom, None, "Backend unavailable")
        self.assertEqual(down["status"]["value"], "error")
        self.assertIsNone(down["status"]["device"])
        self.assertNotIn("components", down)

        f5_view = with_runtime_status(
            f5,
            [
                {
                    "id": "f5-tts",
                    "status": {
                        "value": "unloaded",
                        "started_at": None,
                        "ready_at": None,
                        "error": None,
                        "device": "cuda",
                    },
                }
            ],
            None,
        )
        self.assertEqual(f5_view["status"]["value"], "unloaded")
        self.assertEqual(f5_view["status"]["device"], "cuda")
        self.assertEqual(f5_view["owned_by"], "f5-tts-server")

    def test_upstream_down_catalog_device_is_null(self) -> None:
        client = TestClient(app)
        response = client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        by_id = {item["id"]: item for item in response.json()["data"]}
        self.assertEqual(
            set(by_id),
            {"qwen3-tts-custom", "qwen3-tts-clone", "qwen3-tts-design", "f5-tts"},
        )
        for item in by_id.values():
            self.assertEqual(item["status"]["value"], "error")
            self.assertIsNone(item["status"]["device"])
            self.assertTrue(item["status"]["error"])
            self.assertNotIn("lifecycle", item)
            self.assertNotIn("components", item)
        self.assertEqual(by_id["qwen3-tts-custom"]["owned_by"], "qwen3-tts-server")
        self.assertEqual(by_id["qwen3-tts-clone"]["owned_by"], "qwen3-tts-server")
        self.assertEqual(by_id["qwen3-tts-design"]["owned_by"], "qwen3-tts-server")
        one = client.get("/v1/models/f5-tts")
        self.assertEqual(one.status_code, 200)
        self.assertEqual(one.json()["status"]["value"], "error")
        self.assertIsNone(one.json()["status"]["device"])
        self.assertIn("description", one.json())

    def test_unknown_model_lifecycle_is_404(self) -> None:
        client = TestClient(app)
        for path in ("/v1/models/nope/load", "/v1/models/foo/bar/unload"):
            response = client.post(path)
            self.assertEqual(response.status_code, 404, path)
            self.assertEqual(response.json()["error"]["code"], "model_not_found")

    def test_proxy_load_and_unload(self) -> None:
        calls: list[tuple] = []

        class Client:
            def __init__(self, *_args, **_kwargs) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return False

            async def post(self, url, **kwargs):
                calls.append((url, "json" in kwargs))
                if url.endswith("/qwen3-tts-custom/load"):
                    return _JsonResponse(
                        202,
                        {"model": "qwen3-tts-custom", "state": "loading", "started_at": 1.5},
                    )
                if url.endswith("/qwen3-tts-custom/unload"):
                    return _JsonResponse(202, {"model": "qwen3-tts-custom", "state": "unloading"})
                if url.endswith("/qwen3-tts-clone/unload"):
                    return _JsonResponse(200, {"model": "qwen3-tts-clone", "state": "unloaded"})
                if url.endswith("/f5-tts/load"):
                    return _JsonResponse(200, {"model": "f5-tts", "state": "loaded"})
                if url.endswith("/f5-tts/unload"):
                    return _JsonResponse(409, {"error": {"code": "already_loading"}})
                return _JsonResponse(500, {"error": {"code": "backend_unavailable", "message": url}})

        with mock.patch("app.proxy.httpx.AsyncClient", Client):
            client = TestClient(app)
            loaded = client.post("/v1/models/qwen3-tts-custom/load", json={"device": "cuda:0"})
            self.assertEqual(loaded.status_code, 202)
            self.assertEqual(loaded.json()["state"], "loading")
            self.assertEqual(loaded.json()["model"], "qwen3-tts-custom")
            missing = client.post("/v1/models/qwen3-tts/load")
            self.assertEqual(missing.status_code, 404)
            unloaded = client.post("/v1/models/qwen3-tts-clone/unload")
            self.assertEqual(unloaded.status_code, 200)
            self.assertEqual(unloaded.json()["model"], "qwen3-tts-clone")
            f5_load = client.post("/v1/models/f5-tts/load", json={"device": "cpu"})
            self.assertEqual(f5_load.status_code, 200)
            self.assertEqual(f5_load.json(), {"model": "f5-tts", "state": "loaded"})
            # f5 unload is a single proxy: upstream status and JSON come back unchanged.
            f5_unload = client.post("/v1/models/f5-tts/unload")
            self.assertEqual(f5_unload.status_code, 409)
            self.assertEqual(f5_unload.json()["error"]["code"], "already_loading")

        posted = [url for url, _sent in calls]
        self.assertTrue(any(url.endswith("/v1/models/qwen3-tts-custom/load") and ":59991" in url for url in posted))
        self.assertTrue(any(url.endswith("/v1/models/qwen3-tts-clone/unload") for url in posted))
        self.assertTrue(any(url.endswith("/v1/models/f5-tts/load") and ":59992" in url for url in posted))
        self.assertTrue(all(not sent for _url, sent in calls))
        self.assertFalse(any(url.endswith("/v1/models/qwen3-tts/load") for url in posted))
        self.assertFalse(any(url.endswith("/v1/models/qwen3-tts-custom/unload") for url in posted))


if __name__ == "__main__":
    unittest.main()
