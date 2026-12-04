from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "tts_common"))
sys.path.insert(0, str(ROOT / "gateway" / "tts-gateway"))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import config  # noqa: E402
from app.catalog import get_model  # noqa: E402
from app.main import app  # noqa: E402
from app.validate import validate_speech  # noqa: E402
from tts_common.audio import atempo_filter, encode_speech  # noqa: E402

import numpy as np  # noqa: E402

config.STRICT = True


def _qwen() -> dict:
    model = get_model("qwen3-tts")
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
        self.assertEqual(ids, ["qwen3-tts", "f5-tts"])
        for item in response.json()["data"]:
            self.assertNotIn("backend", item)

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

    def test_qwen_rejects_voice_with_reference(self) -> None:
        exc = _error(
            _qwen(),
            {
                "input": "Привет",
                "voice": "dylan",
                "input_references": [{"type": "audio", "data": "aGk="}],
            },
        )
        self.assertEqual(exc.detail["param"], "voice")

    def test_qwen_rejects_instructions_with_reference(self) -> None:
        exc = _error(
            _qwen(),
            {
                "input": "Привет",
                "instructions": "calm",
                "input_references": [{"type": "audio", "url": "http://127.0.0.1/ref.wav"}],
            },
        )
        self.assertEqual(exc.detail["code"], "unsupported_parameter")
        self.assertEqual(exc.detail["param"], "instructions")

    def test_qwen_clone_without_ref_text(self) -> None:
        payload = validate_speech(
            _qwen(),
            {"input": "Привет", "input_references": [{"data": "aGk=", "format": "wav"}]},
        )
        self.assertIsNone(payload["input_references"][0]["ref_text"])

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
        response = client.post("/v1/audio/speech", json={"model": "qwen3-tts", "input": "Привет", "voice": "dylan"})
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


if __name__ == "__main__":
    unittest.main()
