from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from parse_ui import PARSER_RECIPE
from scripts.cache_contextdp import Screenshot, encoder_recipe, feature_metadata
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import SPLITS
from scripts.train_contextdp_baselines import (
    METHODS, Sample, choose_threshold, cue_f1, fit_models, load_sample, write_predictions,
)
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


class ModalityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.shot = Screenshot("web:6", self.root / "image.png", (10, 20))
        Image.new("RGB", self.shot.size).save(self.shot.path)
        self.digest = hashlib.sha256(self.shot.path.read_bytes()).hexdigest()
        self.row = {"id": self.shot.id, "image_path": "image.png", "image_sha256": self.digest,
                    "width": 10, "height": 20, "cue_labels": {}}
        cache = self.root / "contextdp-cache"
        self.parse = self.shot.artifact(cache, "parses", ".json")
        self.features = self.shot.artifact(cache, "features", ".npz")
        self.parse.parent.mkdir(parents=True)
        self.features.parent.mkdir(parents=True)

    def write_parse(self, status, reason, ocr, elements):
        self.parse.write_text(json.dumps({
            "sample_id": self.shot.id, "image_sha256": self.digest, "size": self.shot.size,
            "parser": PARSER_RECIPE, "device": "cpu", "status": status, "reason": reason,
            "ocr": ocr, "elements": elements,
        }))

    def write_clip(self, digest):
        metadata = feature_metadata(self.shot, digest, "parse-hash", encoder_recipe())
        np.savez(self.features, metadata=json.dumps(metadata), clip=np.ones(512, dtype=np.float32))

    def test_raw_ocr_and_normalized_geometry_are_independent(self):
        word = {"text": "Visible wording", "bbox": [0, 0, 0.5, 0.5]}
        caption = {"text": "Generated caption", "bbox": [0.5, 0.5, 1, 1], "source": "box_yolo_content_yolo"}
        self.write_parse("ok", None, [word], [caption])
        self.write_clip(self.digest)
        sample = load_sample(self.row, self.root)
        self.assertEqual(sample.missing, {})
        self.assertEqual(sample.inputs["ocr"], "Visible wording")
        self.assertEqual(sample.inputs["dimensions"], (10, 20))
        np.testing.assert_array_equal(sample.inputs["geometry"], [1, .75, .75, .5, .5, .25, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(sample.inputs["clip"], np.ones(512))

        self.write_parse("ok", None, [dict(word, text="  ")], [caption])
        self.assertEqual(load_sample(self.row, self.root).missing, {"ocr": "empty_ocr"})
        self.write_parse("empty", "no_regions", [], [])
        self.assertEqual(load_sample(self.row, self.root).missing, {"ocr": "empty_ocr", "geometry": "no_regions"})

    def test_failed_parse_stale_clip_and_unreadable_image(self):
        self.write_clip(self.digest)
        missing = load_sample(self.row, self.root).missing
        self.assertEqual(missing, {"ocr": "missing_or_stale_parse", "geometry": "missing_or_stale_parse"})
        self.write_parse("failed", "parser exception", [], [])
        missing = load_sample(self.row, self.root).missing
        self.assertEqual(missing, {"ocr": "parser_failed", "geometry": "parser_failed"})
        self.write_clip("wrong-image")
        sample = load_sample(self.row, self.root)
        self.assertEqual(sample.missing["clip"], "missing_or_invalid_clip")
        self.assertIn("dimensions", sample.inputs)
        self.shot.path.write_bytes(b"broken")
        sample = load_sample(self.row, self.root)
        self.assertEqual(set(sample.inputs), {"majority"})
        self.assertEqual(sample.missing["clip"], sample.missing["dimensions"])


class BaselineTests(unittest.TestCase):
    def test_threshold_ties_sparsity_and_abstentions(self):
        labels = np.array([1, 1, 0, 0])
        # Both .45 and .55 attain 2/3 F1. At .50 the two negatives are detected.
        scores = np.array([.55, .45, .50, .50])
        self.assertEqual(choose_threshold(labels, labels, scores), .55)
        self.assertEqual(choose_threshold(labels[1:], labels, scores), .50)
        self.assertEqual(choose_threshold(labels, labels[1:], scores[1:]), .50)
        self.assertEqual(choose_threshold(labels, labels, np.full(4, np.nan)), .50)
        self.assertEqual(cue_f1(labels, np.array([.50, np.nan, .49, np.nan]), .50), .50)

    def test_fit_uses_only_available_training_rows_and_preserves_abstentions(self):
        def sample(i, word):
            labels = {"A": int(i % 3 == 0), "MASKED": None, "B": int(i % 2 == 0)}
            inputs = {"ocr": word, "clip": [i], "geometry": [i], "majority": [0], "dimensions": [10, i + 5]}
            return Sample(f"web:{i}", labels, inputs, {})

        train = [sample(i, f"training token{i}") for i in range(8)]
        valid = [sample(i, "heldoutword") for i in range(100, 106)]
        del train[0].inputs["clip"]
        del valid[0].inputs["ocr"]
        valid[0].missing["ocr"] = "empty_ocr"
        valid[1].inputs["geometry"] = [1, 2]  # This row alone fails inference.
        with redirect_stdout(StringIO()):
            frozen = fit_models({"web": train}, {"web": valid})
            self.assertNotIn("heldoutword", frozen["ocr"]["web"][0]["tfidf"].vocabulary_)
            self.assertEqual(frozen["clip"]["web"][0]["standardscaler"].mean_.item(), 4)
            self.assertEqual(frozen["geometry"]["web"][0]["standardscaler"].mean_.item(), 3.5)
            output = Path(self.enterContext(tempfile.TemporaryDirectory()))
            expected = {(s.id, cue) for s in valid for cue in ("A", "B")}
            write_predictions(frozen, {"web": valid}, expected, output)
        for method in METHODS:
            rows = list(map(json.loads, (output / f"{method}.jsonl").read_text().splitlines()))
            for row in rows:
                reason = {("ocr", valid[0].id): "empty_ocr",
                          ("geometry", valid[1].id): "inference_failed"}.get((method, row["id"]))
                if reason:
                    self.assertEqual((row["decision"], row["score"], row["reason"]),
                                     ("insufficient_evidence", None, reason))
                else:
                    self.assertIsNotNone(row["score"])
                if method == "majority":
                    self.assertEqual(row["score"], 0)

    def test_published_validation_files_cover_split_and_match_frozen_thresholds(self):
        results = MANIFEST.parent / "baselines"
        thresholds = json.loads((results / "thresholds.json").read_text())
        ids = set((SPLITS / "validation.txt").read_text().splitlines())
        expected = expected_pairs(map(json.loads, MANIFEST.read_text().splitlines()), ids)
        self.assertEqual((len(ids), len(expected)), (99, 557))
        for method in METHODS:
            lines = (results / "validation" / f"{method}.jsonl").read_text().splitlines()
            validate_predictions(lines, expected)
            for row in map(json.loads, lines):
                platform = row["id"].split(":")[0]
                threshold = thresholds[method][platform][row["cue"]]
                self.assertEqual(row["decision"], "detected" if row["score"] >= threshold else "not_detected")


if __name__ == "__main__":
    unittest.main()
