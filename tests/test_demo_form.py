from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "tts_common"))
sys.path.insert(0, str(ROOT / "gateway" / "tts-gateway"))

from app.catalog import MODELS, public_model  # noqa: E402
from demo.form import (  # noqa: E402
    clamp_speed,
    forms_from_catalog,
    others_to_unload,
    render_parameters,
    state_word,
)


def _forms():
    return forms_from_catalog([public_model(model) for model in MODELS])


class DemoFormTests(unittest.TestCase):
    def test_qwen_and_f5_expose_different_fields(self) -> None:
        forms = _forms()
        qwen = forms["qwen3-tts-custom"]
        clone = forms["qwen3-tts-clone"]
        design = forms["qwen3-tts-design"]
        f5 = forms["f5-tts"]

        self.assertEqual(
            [field.name for field in qwen.fields],
            ["voice", "language", "instructions", "speed", "response_format"],
        )
        self.assertEqual(
            [field.name for field in clone.fields],
            ["language", "speed", "response_format", "input_references", "ref_text"],
        )
        self.assertTrue(clone.field("input_references").required)
        self.assertFalse(clone.field("ref_text").required)
        self.assertEqual(
            [field.name for field in design.fields],
            ["language", "instruct", "speed", "response_format"],
        )
        self.assertTrue(design.field("instruct").required)
        self.assertIsNone(design.field("voice"))
        self.assertIsNone(design.field("input_references"))
        self.assertTrue(design.field("speed").backend)
        self.assertEqual(
            [field.name for field in f5.fields],
            ["speed", "response_format", "input_references", "ref_text"],
        )
        self.assertEqual((qwen.field("speed").minimum, qwen.field("speed").maximum), (0.25, 4.0))
        self.assertEqual((f5.field("speed").minimum, f5.field("speed").maximum), (0.5, 2.0))
        self.assertEqual(f5.field("response_format").values, ("wav",))
        self.assertTrue(f5.field("input_references").required)
        self.assertTrue(f5.field("ref_text").required)
        self.assertIsNone(qwen.field("input_references"))

    def test_backend_fields_are_marked_and_model_fields_are_not(self) -> None:
        forms = _forms()
        qwen = forms["qwen3-tts-custom"]
        f5 = forms["f5-tts"]
        self.assertTrue(qwen.field("speed").backend)
        self.assertFalse(f5.field("speed").backend)
        self.assertTrue(qwen.field("response_format").backend)
        self.assertTrue(f5.field("response_format").backend)
        self.assertFalse(qwen.field("voice").backend)
        qwen_text = render_parameters(qwen)
        f5_text = render_parameters(f5)
        self.assertIn("`speed*`", qwen_text)
        self.assertIn("`speed`", f5_text)
        self.assertNotIn("`speed*`", f5_text)
        self.assertIn("`response_format*`", qwen_text)
        self.assertIn("`response_format*`", f5_text)
        self.assertIn("+ перед ударной гласной", f5_text)
        self.assertNotIn("+ перед ударной гласной", qwen_text)
        self.assertNotIn("параметр модели", f5_text)
        self.assertIn("vivian", qwen_text)

    def test_switch_unloads_the_other_resident_model(self) -> None:
        items = [
            {"id": "qwen3-tts", "status": {"value": "loaded"}, "components": [
                {"id": "qwen3-tts-custom", "status": {"value": "loaded"}},
                {"id": "qwen3-tts-clone", "status": {"value": "unloaded"}},
            ]},
            {"id": "f5-tts", "status": {"value": "unloaded"}},
        ]
        self.assertEqual(others_to_unload(items, "f5-tts"), ["qwen3-tts"])
        self.assertEqual(others_to_unload(items, "qwen3-tts"), [])
        text = render_parameters(_forms()["f5-tts"], "loading")
        self.assertTrue(text.startswith("**f5-tts** · загружается"))
        self.assertEqual(state_word("unloading"), "выгружается")
        self.assertEqual(state_word("loaded"), "загружена")

    def test_speed_clamps_to_the_selected_model(self) -> None:
        forms = _forms()
        self.assertEqual(clamp_speed(forms["qwen3-tts-custom"], 3.5), 3.5)
        self.assertEqual(clamp_speed(forms["f5-tts"], 3.5), 2.0)
        self.assertEqual(clamp_speed(forms["f5-tts"], 0.1), 0.5)


if __name__ == "__main__":
    unittest.main()
