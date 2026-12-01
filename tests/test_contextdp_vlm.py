import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image
import torch

from parse_ui import PARSER_RECIPE
from scripts.cache_contextdp import Screenshot
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import SPLITS
from scripts.run_contextdp_vlm import (
    PUBLISHED, FrozenVLM, answer_score, collect_scores, fit_thresholds, load_inputs, write_predictions,
)
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


class VLMTests(unittest.TestCase):
    def test_next_token_score_and_abstentions(self):
        score, reason = answer_score(torch.tensor([1., 0., -1.]))
        self.assertAlmostEqual(score, 0.7310586)
        self.assertIsNone(reason)
        self.assertAlmostEqual(answer_score(torch.tensor([0., 1., -1.]))[0], 1 - score)
        self.assertEqual(answer_score(torch.tensor([0., 1., 1.])), (None, "model_unknown"))
        self.assertEqual(answer_score(torch.tensor([0., 1., 2.])), (None, "model_unknown"))
        self.assertEqual(answer_score(torch.tensor([1., torch.nan, 0.])), (None, "nonfinite_logits"))

    def test_processor_receives_image_ocr_supported_cues_and_frozen_size(self):
        model = FrozenVLM.__new__(FrozenVLM)
        model.recipe = json.loads((PUBLISHED / "recipe.json").read_text())
        model.processor, model.model = Mock(), Mock()
        model.processor.apply_chat_template.return_value.to.return_value = {"input_ids": torch.tensor([[1]])}
        model.answer_ids = [2, 0, 1]
        model.model.return_value.logits = torch.tensor([[[0., -1., 1.]]])
        cues = ["ACTIVITY MESSAGE", "LOW STOCK MESSAGE"]
        with Image.new("RGB", (16, 16)) as image:
            score, _ = model.score(image, "Only two left", cues, cues[1])
            self.assertAlmostEqual(score, 0.7310586)
            args, kwargs = model.processor.apply_chat_template.call_args
            content = args[0][0]["content"]
            self.assertIs(content[0]["image"], image)
            prompt = content[1]["text"]
            for text in (*cues, "Only two left", model.recipe["descriptions"][cues[1]]):
                self.assertIn(text, prompt)
            self.assertNotIn("NAGGING", prompt)
            self.assertTrue(kwargs["add_generation_prompt"])
            self.assertEqual(kwargs["processor_kwargs"]["images_kwargs"]["size"], model.recipe["image_size"])

    def test_required_inputs_empty_ocr_and_per_cue_failure(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shot = Screenshot("web:1", root / "source-name.png", (16, 32))
        Image.new("L", shot.size).save(shot.path)
        digest = hashlib.sha256(shot.path.read_bytes()).hexdigest()
        row = {"id": shot.id, "image_path": shot.path.name, "width": 16, "height": 32,
               "image_sha256": digest, "platform": "web", "cue_labels": {"A": 1, "B": 0, "C": None}}
        parse = shot.artifact(root / "contextdp-cache", "parses", ".json")
        parse.parent.mkdir(parents=True)
        record = {"sample_id": shot.id, "size": shot.size, "image_sha256": digest, "parser": PARSER_RECIPE,
                  "device": "cpu", "status": "empty", "reason": "no_regions", "ocr": [], "elements": []}
        parse.write_text(json.dumps(record))

        def score(image, ocr, cues, cue):
            self.assertEqual((image.mode, image.size, ocr, cues), ("RGB", shot.size, "", ["A", "B"]))
            if cue == "B":
                raise RuntimeError("failed cue")
            return .5, None

        rows, ids = {shot.id: row}, [shot.id]
        scores = collect_scores(Mock(score=score), rows, ids, root)
        path = root / "predictions.jsonl"
        write_predictions(path, rows, ids, scores, {"web": {"A": .5, "B": .5}})
        first, second = map(json.loads, path.read_text().splitlines())
        self.assertEqual(first["decision"], "detected")
        self.assertEqual((second["score"], second["decision"], second["reason"]),
                         (None, "insufficient_evidence", "inference_failed"))

        word = {"text": " Open ", "bbox": [0, 0, 1, 1]}
        record.update(status="ok", reason=None, ocr=[word, dict(word, text=" now ")],
                      elements=[dict(word, text="generated caption", source="box_yolo_content_yolo")])
        parse.write_text(json.dumps(record))
        (image, text), reason = load_inputs(row, root)
        image.close()
        self.assertEqual((text, reason), ("Open now", None))
        shot.path.write_bytes(b"unrelated bytes")
        self.assertEqual(load_inputs(row, root), (None, "missing_or_invalid_image"))
        record.update(status="failed", reason="parser error", elements=[], ocr=[])
        parse.write_text(json.dumps(record))
        self.assertEqual(load_inputs(row, root), (None, "parser_failed"))
        parse.write_text(json.dumps(dict(record, image_sha256="stale")))
        self.assertEqual(load_inputs(row, root), (None, "missing_or_stale_parse"))

    def test_published_validation_coverage_thresholds_and_decisions(self):
        rows = {r["id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}
        train = (SPLITS / "train.txt").read_text().splitlines()
        valid = (SPLITS / "validation.txt").read_text().splitlines()
        expected = expected_pairs(rows.values(), set(valid))
        self.assertEqual((len(valid), len(expected)), (99, 557))
        lines = (PUBLISHED / "validation/qwen3_vl_2b.jsonl").read_text().splitlines()
        validate_predictions(lines, expected)
        scores = {(r["id"], r["cue"]): (r["score"], r.get("reason")) for r in map(json.loads, lines)}
        receipt = json.loads((PUBLISHED / "thresholds.json").read_text())
        self.assertEqual(receipt["recipe_sha256"], hashlib.sha256((PUBLISHED / "recipe.json").read_bytes()).hexdigest())
        thresholds = fit_thresholds(rows, train, valid, scores)
        self.assertEqual(thresholds, receipt["thresholds"])
        for r in map(json.loads, lines):
            if r["score"] is not None:
                detected = r["score"] >= thresholds[rows[r["id"]]["platform"]][r["cue"]]
                self.assertEqual(r["decision"], "detected" if detected else "not_detected")


if __name__ == "__main__":
    unittest.main()
