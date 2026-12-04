import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops

from scripts import predict_screenshot as cli


class ScreenshotCommandTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root / "new screenshot.png"
        Image.new("L", (200, 100), color=150).save(self.source)
        self.output = root / "result"
        self.parser = self.enterContext(patch.object(cli, "parse_screenshot",
                                                     return_value={"ocr": [], "elements": []}))
        self.model = self.enterContext(patch.object(cli, "FrozenVLM"))
        self.model.return_value.score.return_value = (0.0, None)

    def run_cli(self, platform):
        status = cli.main([str(self.source), "--platform", platform, "--output-dir", str(self.output)])
        return status, json.loads((self.output / "prediction.json").read_text())

    def assert_unmarked(self, result):
        with Image.open(self.source) as source, Image.open(self.output / result["overlay"]) as overlay:
            self.assertEqual(overlay.size, source.size)
            self.assertIsNone(ImageChops.difference(overlay, source.convert("RGB")).getbbox())

    def test_detection_at_threshold_with_empty_parse_and_partial_abstention(self):
        def score(image, ocr, cues, cue):
            self.assertEqual((image.mode, image.size, ocr, len(cues)), ("RGB", (200, 100), "", 7))
            if cue == "COUNTDOWN TIMER":
                return .95, None
            if cue == "DEFAULT CHOICE":
                return None, "model_unknown"
            return 0., None

        self.model.return_value.score.side_effect = score
        status, result = self.run_cli("web")
        self.assertEqual((status, result["decision"]), (0, "detected"))
        rows = {p["cue"]: p for p in result["predictions"]}
        self.assertEqual(rows["COUNTDOWN TIMER"]["decision"], "detected")
        self.assertEqual(rows["COUNTDOWN TIMER"]["region_reason"], "no_parser_regions")
        self.assertEqual(rows["DEFAULT CHOICE"]["reason"], "model_unknown")
        self.assertNotIn("NAGGING", rows)
        self.parser.assert_called_once_with(self.source.read_bytes(), "cpu")
        self.assert_unmarked(result)

    def test_no_detected_cue(self):
        status, result = self.run_cli("mobile")
        self.assertEqual((status, result["decision"]), (0, "no_detected_cue"))
        self.assertEqual(len(result["predictions"]), 5)
        self.assertTrue(all(p["decision"] == "not_detected" for p in result["predictions"]))
        self.assert_unmarked(result)

    def test_partial_abstention_with_raw_ocr(self):
        self.parser.return_value = {"elements": [], "ocr": [{"text": " Subscribe ", "bbox": [.2, .1, .8, .4]}]}

        def score(image, ocr, cues, cue):
            self.assertEqual(ocr, "Subscribe")
            return (None, "model_unknown") if cue == "NAGGING" else (0., None)

        self.model.return_value.score.side_effect = score
        status, result = self.run_cli("mobile")
        self.assertEqual((status, result["decision"]), (0, "insufficient_evidence"))
        nagging = next(p for p in result["predictions"] if p["cue"] == "NAGGING")
        self.assertEqual((nagging["score"], nagging["reason"]), (None, "model_unknown"))
        self.assert_unmarked(result)

    def test_parser_failure_abstains_on_every_supported_cue(self):
        self.parser.side_effect = subprocess.CalledProcessError(1, "parser")
        status, result = self.run_cli("web")
        self.assertEqual((status, result["decision"]), (1, "insufficient_evidence"))
        self.assertTrue(all(p["reason"] == "parser_failed" for p in result["predictions"]))
        self.model.assert_not_called()
        self.assert_unmarked(result)

    def test_unreadable_input_returns_json_without_overlay(self):
        self.source.write_bytes(b"invalid image")
        status, result = self.run_cli("mobile")
        self.assertEqual((status, result["decision"]), (1, "insufficient_evidence"))
        self.assertIsNone(result["size"])
        self.assertIsNone(result["overlay"])
        self.assertEqual(len(result["predictions"]), 5)
        for row in result["predictions"]:
            self.assertEqual((row["decision"], row["score"], row["reason"], row["regions"]),
                             ("insufficient_evidence", None, "missing_or_invalid_image", []))
        self.parser.assert_not_called()
        self.model.assert_not_called()


class PublishedScreenshotTests(unittest.TestCase):
    def test_observatory_example_matches_overlay(self):
        directory = Path("examples/single-screenshot")
        result = json.loads((directory / "prediction.json").read_text())
        path = directory / result["image"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), result["sha256"])
        marked = [p for p in result["predictions"] if p["regions"]]
        self.assertEqual({p["cue"] for p in marked}, {"COUNTDOWN TIMER", "LIMITED TIME MESSAGE"})
        with Image.open(path) as source, Image.open(directory / result["overlay"]) as overlay:
            self.assertEqual(source.size, tuple(result["size"]))
            self.assertEqual(overlay.size, source.size)
            original = source.convert("RGB")
            rendered = cli.draw_overlay(original, result["predictions"])
            for row in marked:
                self.assertEqual(row["decision"], "detected")
                region = row["regions"][0]
                self.assertEqual(region["text_source"], "ocr")
                self.assertIn("Ticket sale ends in", region["text"])
                left, top, right, bottom = map(round, region["bbox_xyxy"])
                for point in ((left, (top + bottom) // 2), (right, (top + bottom) // 2)):
                    self.assertEqual(overlay.getpixel(point), (0, 122, 235))
                    self.assertEqual(rendered.getpixel(point), overlay.getpixel(point))
                    self.assertNotEqual(overlay.getpixel(point), original.getpixel(point))
