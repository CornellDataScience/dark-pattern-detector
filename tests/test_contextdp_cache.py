import csv
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from parse_ui import BenchmarkParser
from scripts import cache_contextdp as cache


def parsed_word(text):
    word = {"text": text, "bbox": [0, 0.25, 0.5, 0.75]}
    return {"ocr": [word], "elements": [{**word, "source": "box_ocr_content_ocr"}]}


class PublishedCoverageTests(unittest.TestCase):
    def test_ledger_accounts_for_every_pinned_image_and_feature_row(self):
        benchmark = Path(__file__).resolve().parents[1] / "benchmark/contextdp"
        manifest = {row["id"]: row["image_sha256"] for row in
                    map(json.loads, (benchmark / "manifest.jsonl").read_text().splitlines())}
        with (benchmark / "cache/coverage.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertCountEqual([row["id"] for row in rows], list(manifest))
        for row in rows:
            with self.subTest(id=row["id"]):
                self.assertEqual(row["image_sha256"], manifest[row["id"]])
                for key in ("parse_sha256", "features_sha256"):
                    self.assertRegex(row[key], r"^[0-9a-f]{64}$")
                self.assertEqual(row["clip_rows"], "1")
                elements = int(row["ocr_elements"]) + int(row["caption_elements"])
                if row["parse_status"] == "failed":
                    self.assertTrue(row["reason"])
                    self.assertEqual(row["minilm_rows"], "")
                else:
                    self.assertEqual(row["parse_status"], "ok" if elements else "empty")
                    self.assertEqual(int(row["minilm_rows"]), elements)


class CacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(directory.name)
        self.output = self.root / "cache"
        sources = {}
        for platform, image_id, shade in (("web", 6, 24), ("mobile", 0, 93)):
            folder = self.root / platform
            folder.mkdir()
            Image.new("RGB", (10, 20), (shade, 0, 0)).save(folder / "different-name.png")
            source = {"images": [{"id": image_id, "file_name": "different-name.png",
                                  "width": 10, "height": 20}], "annotations": ["unused"]}
            contents = json.dumps(source).encode()
            (folder / "result.json").write_bytes(contents)
            sources[platform] = hashlib.sha256(contents).hexdigest()
        with patch.dict(cache.ANNOTATION_SHA256, sources):
            self.rows = cache.screenshots(self.root)
        self.assertEqual([row.id for row in self.rows], ["web:6", "mobile:0"])

    def parse(self, infer):
        loader = Mock(return_value=infer)
        cache.parse_all(self.rows, self.output, self.root, "cpu", loader)
        return loader

    def test_resume_after_interruption_retries_failures_and_invalidates_changed_inputs(self):
        infer = Mock(side_effect=[parsed_word("first"), KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            self.parse(infer)
        failure = Mock(side_effect=ValueError("bad crop"))
        self.parse(failure)
        self.assertEqual([call.args[0] for call in failure.call_args_list], ["mobile:0"])
        second = self.rows[1].artifact(self.output, "parses", ".json")
        self.assertEqual(json.loads(second.read_bytes())["reason"], "ValueError: bad crop")
        empty = Mock(return_value={"ocr": [], "elements": []})
        self.parse(empty)
        recovered = json.loads(second.read_bytes())
        self.assertEqual((recovered["status"], recovered["previous_failure"]),
                         ("empty", "ValueError: bad crop"))
        self.parse(empty).assert_not_called()
        first = self.rows[0].artifact(self.output, "parses", ".json")
        Image.new("RGB", (10, 20), "white").save(self.rows[0].path)
        second.write_text(json.dumps({**recovered, "parser": {"version": "old"}}))
        changed = Mock(side_effect=[parsed_word("new pixels"), parsed_word("new model")])
        self.parse(changed)
        self.assertEqual([call.args[0] for call in changed.call_args_list], ["web:6", "mobile:0"])
        saved = first.read_bytes()
        with self.assertRaises(KeyboardInterrupt), cache.atomic_output(first) as writer:
            writer.write(b"{")
            raise KeyboardInterrupt
        self.assertEqual(first.read_bytes(), saved)

    def test_ocr_free_and_empty_parses_preserve_generated_caption_provenance(self):
        model = BenchmarkParser.__new__(BenchmarkParser)
        model.detector, model.captioner, model.utils = object(), object(), Mock()
        model.utils.check_ocr_box.return_value = (([], []), None)
        model.utils.predict_yolo.return_value = (torch.tensor([[2, 5, 8, 15]]), [], [])
        model.utils.int_box_area.return_value = 60
        model.utils.remove_overlap_new.side_effect = lambda icons, **kw: [i["bbox"] for i in icons]
        model.utils.get_parsed_content_icon.return_value = ["play button"]
        with Image.open(self.rows[1].path) as image:
            record = model("mobile:0", image)
            model.utils.predict_yolo.return_value = (torch.empty(0, 4), [], [])
            self.assertEqual(model("mobile:0", image), {"elements": [], "ocr": []})
        self.assertEqual(record["ocr"], [])
        item, = record["elements"]
        self.assertEqual((item["text"], item["source"]), ("play button", "box_yolo_content_yolo"))
        np.testing.assert_allclose(item["bbox"], [0.2, 0.25, 0.8, 0.75])
        model.utils.get_parsed_content_icon.assert_called_once()

    def test_feature_rows_follow_pixels_and_elements_and_audit_detects_stale_outputs(self):
        parse = parsed_word("sale")
        parse["elements"].append({"text": "cart icon", "bbox": [0.5, 0, 1, 0.25],
                                  "source": "box_yolo_content_yolo"})
        self.parse(Mock(side_effect=[parse, ValueError("parse failure")]))
        clip = Mock(side_effect=lambda images, *args: torch.tensor(
            [[float(im.getpixel((0, 0))[0])] * 512 for im in images]))
        adapter = Mock()
        adapter.encode_texts.return_value = torch.eye(2, 384)
        def encode():
            with patch("fusion_model.load_clip_encoder", return_value=(None, None)), \
                 patch("fusion_model.encode_images", clip), \
                 patch("ui_encoder.load_ui_adapter", return_value=adapter):
                cache.encode_all(self.rows, self.output)
        encode()
        adapter.encode_texts.assert_called_once_with(["sale", "cart icon"])
        for row, color, count in zip(self.rows, (24, 93), (2, 0)):
            with np.load(row.artifact(self.output, "features", ".npz"), allow_pickle=False) as data:
                self.assertEqual(json.loads(data["metadata"].item())["sample_id"], row.id)
                np.testing.assert_array_equal(data["clip"], np.full(512, color))
                self.assertEqual(data["minilm"].shape, (count, 384))
        encode()
        clip.assert_called_once()
        totals = {row.id.split(":")[0]: hashlib.sha256(hashlib.sha256(
            row.path.read_bytes()).digest()).hexdigest() for row in self.rows}
        report = self.output / "coverage.csv"
        with patch.dict(cache.IMAGE_SET_SHA256, totals):
            cache.audit(self.rows, self.output, report)
            verified = report.read_bytes()
            with report.open() as file:
                web, mobile = csv.DictReader(file)
            self.assertEqual((web["caption_elements"], web["minilm_rows"]), ("1", "2"))
            self.assertEqual((mobile["parse_status"], mobile["clip_rows"], mobile["minilm_rows"]),
                             ("failed", "1", ""))
            with Image.open(self.rows[0].artifact(self.output, "review", ".png")) as overlay:
                self.assertEqual(overlay.size, (10, 20))
            path = self.rows[0].artifact(self.output, "parses", ".json")
            edited = json.loads(path.read_bytes())
            edited["elements"][0]["text"] = "different OCR"
            path.write_text(json.dumps(edited))
            with self.assertRaisesRegex(SystemExit, "web:6: missing or stale features"):
                cache.audit(self.rows, self.output, report)
            self.assertEqual(report.read_bytes(), verified)
            encode()
            cache.audit(self.rows, self.output, report)
            self.assertEqual(clip.call_count, 2)
            self.rows[1].artifact(self.output, "features", ".npz").write_bytes(b"partial")
            with self.assertRaisesRegex(SystemExit, "mobile:0: missing or stale features"):
                cache.audit(self.rows, self.output, report)
            self.parse(Mock(return_value={"ocr": [], "elements": []}))
            adapter.encode_texts.return_value = torch.empty(0, 384)
            encode()
            cache.audit(self.rows, self.output, report)
            with report.open() as file:
                _, recovered = csv.DictReader(file)
            self.assertEqual((recovered["parse_status"], recovered["minilm_rows"],
                              recovered["previous_failure"]), ("empty", "0", "ValueError: parse failure"))


if __name__ == "__main__":
    unittest.main()
