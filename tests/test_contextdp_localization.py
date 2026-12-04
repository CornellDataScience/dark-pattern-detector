import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.contextdp_regions import attach_regions, fit_ranker, iou, parser_regions, pixel_box, score_localization
from scripts.localize_contextdp import PUBLISHED, evaluate, load_regions, load_release, select_detector
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import SPLITS
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


def read_jsonl(path):
    return list(map(json.loads, path.read_text().splitlines()))


class LocalizationTests(unittest.TestCase):
    def test_original_pixels_ocr_provenance_and_stable_deduplication(self):
        word = {"bbox": [.25, .125, .75, .5], "text": "Enable"}
        caption = {"bbox": [.8, .1, 1., .3], "text": "toggle", "source": "box_yolo_content_yolo"}
        regions = parser_regions({"elements": [dict(word, source="box_yolo_content_ocr"), caption],
                                  "ocr": [word, dict(word, text="Enabled")]})
        self.assertEqual([r["parser_id"] for r in regions], ["elements:0", "elements:1", "ocr:1"])
        self.assertEqual([r["text_source"] for r in regions], ["ocr", "generated_caption", "ocr"])
        self.assertEqual(pixel_box(regions[0], (800, 400)), [200, 50, 600, 200])

    def test_mobile_row_connects_a_label_to_its_control(self):
        label = {"bbox": [.05, .50, .31, .54], "text": "Share data"}
        toggle = {"bbox": [.85, .505, .95, .535], "text": "checked toggle", "source": "box_yolo_content_yolo"}
        other = {"bbox": [.05, .75, .4, .79], "text": "Account"}
        record = {"elements": [label, toggle, other], "ocr": [label, other]}
        regions = parser_regions(record, platform="mobile", size=(320, 640))
        row, = [r for r in regions if r["parser_id"].startswith("row:")]
        self.assertEqual(row["member_ids"], ["elements:0", "elements:1"])
        self.assertEqual((row["text"], row["text_source"], row["icon_captions"]),
                         ("Share data", "ocr", "checked toggle"))
        target = [0, .49, 1, .55]
        self.assertLess(max(iou(r["box"], target) for r in regions[:3]), .5)
        self.assertGreater(iou(row["box"], target), .8)
        self.assertFalse(any(r["parser_id"].startswith("row:") for r in
                             parser_regions(record, platform="web", size=(640, 320))))
        self.assertEqual(regions, parser_regions(dict(record, sample_id="mobile:42", size=[320, 640])))

    def test_multiline_group_keeps_its_members_and_clips_padding(self):
        ocr = [{"bbox": [0, 0, .4, .04], "text": "Enable"},
               {"bbox": [.02, .06, .35, .10], "text": "notifications"},
               {"bbox": [.02, .80, .4, .85], "text": "Unrelated"}]
        regions = parser_regions({"ocr": ocr, "elements": []}, platform="mobile", size=(320, 640))
        proposals = regions[len(ocr):]
        panel, = [r for r in proposals if r["member_ids"] == ["ocr:0", "ocr:1"]]
        self.assertEqual((panel["text"], panel["box"][:2]), ("Enable notifications", [0., 0.]))
        self.assertLess(panel["box"][3], ocr[2]["bbox"][1])
        self.assertEqual(len({tuple(r["box"]) for r in regions}), len(regions))
        self.assertEqual(len({r["parser_id"] for r in regions}), len(regions))

    def test_group_with_blank_ocr_keeps_caption_provenance(self):
        blank = {"bbox": [.05, .20, .30, .24], "text": " "}
        icon = {"bbox": [.80, .20, .90, .24], "text": "a check mark", "source": "box_yolo_content_yolo"}
        regions = parser_regions({"elements": [blank, icon], "ocr": [blank]},
                                 platform="mobile", size=(300, 600))
        row, = [r for r in regions if r["parser_id"].startswith("row:")]
        self.assertEqual((row["text"], row["text_source"]), ("a check mark", "generated_caption"))

    def test_competing_cues_rank_independently_and_preserve_empty_evidence(self):
        rows, candidates = [], {}
        for i in range(8):
            key = f"web:{i}"
            words = ["Time remaining", "Only two left"]
            if i % 2:
                words.reverse()
            elements = [{"bbox": [j / 2, 0, (j + 1) / 2, 1], "text": text,
                         "source": "box_yolo_content_yolo" if text == "Time remaining" else "box_ocr_content_ocr"}
                        for j, text in enumerate(words)]
            candidates[key] = parser_regions({"elements": elements, "ocr": []})
            refs = [{"cue": cue, "bbox_xywh": [100 * words.index(text), 0, 100, 50]}
                    for text, cue in (("Time remaining", "TIMER"), ("Only two left", "STOCK"))]
            rows.append({"id": key, "platform": "web", "width": 200, "height": 50, "reference_boxes": refs,
                         "cue_labels": {"TIMER": 1, "STOCK": 1, "OTHER": 0}})
        weights = fit_ranker(rows, candidates, 0.5)
        decisions = [{"id": "fresh", "cue": cue, "decision": "detected", "score": .9}
                     for cue in ("TIMER", "STOCK", "OTHER")]
        regions = candidates["web:1"]
        timer, stock, missing = attach_regions(decisions, "web", regions, (200, 50), weights, .5)
        self.assertEqual(timer["regions"][0]["text"], "Time remaining")
        self.assertEqual(timer["regions"][0]["text_source"], "generated_caption")
        self.assertEqual(stock["regions"][0]["text"], "Only two left")
        self.assertEqual((missing["regions"], missing["region_reason"]), ([], "no_supporting_region"))
        self.assertEqual(attach_regions(decisions[:1], "web", regions, (200, 50), weights, 1)[0]["regions"], [])
        for record in (None, {"status": "failed"}, {"status": "empty", "ocr": [], "elements": []}):
            ranked = attach_regions(decisions[:1], "web", parser_regions(record), (200, 50), weights, .5)
            self.assertEqual(ranked[0], dict(decisions[0], regions=[], region_reason="no_parser_regions"))
        abstention = dict(decisions[0], decision="insufficient_evidence", score=None, reason="parser_failed")
        self.assertEqual(attach_regions([abstention], "web", regions, (200, 50), weights, .5),
                         [dict(abstention, regions=[])])

    def test_top_region_any_reference_inclusive_iou_and_all_misses(self):
        cues = ("MATCH", "WRONG_TOP", "MISSED_CUE", "ABSENT_ROW", "ABSTAINED", "NO_REGION")
        refs = [{"cue": cue, "bbox_xywh": [0, 0, 100, 50]} for cue in cues]
        refs[0:0] = [{"cue": "MATCH", "bbox_xywh": [120, 0, 80, 50]},
                     {"cue": "NO DP", "bbox_xywh": [0, 0, 100, 50]}]
        row = {"id": "web:1", "width": 200, "height": 100, "platform": "web", "reference_boxes": refs}
        other = dict(row, id="web:2", reference_boxes=[refs[-1]])
        half = {"bbox_xyxy": [0, 0, 50, 50]}
        off = {"bbox_xyxy": [100, 50, 200, 100]}
        predictions = {(row["id"], cue): {"decision": decision, "regions": ranked}
                       for cue, decision, ranked in (("MATCH", "detected", [half]),
                                                     ("WRONG_TOP", "detected", [off, half]),
                                                     ("MISSED_CUE", "not_detected", []),
                                                     ("ABSTAINED", "insufficient_evidence", []),
                                                     ("NO_REGION", "detected", []))}
        candidates = {"web:1": [{"box": [0, 0, .25, .5]}, {"box": [.5, .5, 1, 1]}]}
        details, groups = score_localization([row, other], candidates, predictions, {"web:2"})
        by_cue = {r["cue"]: r for r in details if r["id"] == "web:1"}
        self.assertEqual(set(by_cue), set(cues))
        self.assertEqual((by_cue["MATCH"]["top_iou"], by_cue["MATCH"]["hit"]), (.5, True))
        self.assertEqual((by_cue["WRONG_TOP"]["top_iou"], by_cue["WRONG_TOP"]["hit"]), (0, False))
        self.assertEqual(by_cue["ABSENT_ROW"]["decision"], "missing_prediction")
        self.assertEqual(groups["verified"]["web"], {"positives": 6, "detected": 3, "with_region": 2,
                         "top1_hits": 1, "parser_reachable": 6, "top1_recall": 1 / 6, "parser_ceiling": 1.})
        self.assertEqual((groups["unverified"]["web"]["positives"], details[-1]["best_parser_iou"]), (1, 0))

    def test_release_selection_breaks_ties_by_coverage_then_protocol_order(self):
        rows = [{"id": f"{p}:{i}", "platform": p, "cue_labels": {"C": int(i < 2)}}
                for p in ("web", "mobile") for i in range(4)]

        def predict(owner, name, expected):
            # Every candidate misses all positives. Only OCR also abstains on negatives.
            return [{"id": key, "cue": cue, "decision": "insufficient_evidence" if name == "ocr"
                     and key.endswith(("2", "3")) else "not_detected"} for key, cue in expected]

        with patch("scripts.localize_contextdp.published_predictions", side_effect=predict):
            winner, candidates = select_detector(rows, rows)
        self.assertEqual(winner, "clip")
        self.assertEqual(len(candidates), 6)
        self.assertEqual(candidates["ocr"]["web"], {"macro_f1": 0., "scored": 2, "pairs": 4})

    def test_published_release_detector_and_validation_results(self):
        rows = {r["id"]: r for r in read_jsonl(MANIFEST)}
        train = [rows[k] for k in (SPLITS / "train.txt").read_text().splitlines()]
        ids = (SPLITS / "validation.txt").read_text().splitlines()
        valid = [rows[k] for k in ids]
        release = json.loads((PUBLISHED / "release.json").read_text())
        winner, metrics = select_detector(train, valid)
        self.assertEqual((winner, metrics), (release["detector"], release["validation_candidates"]))
        _, thresholds, weights, min_score = load_release()
        with patch("scripts.localize_contextdp.PROPOSAL_RECIPE", {"version": 0}):
            with self.assertRaisesRegex(ValueError, "region proposal recipe"):
                load_release()
        model_rows = read_jsonl(MANIFEST.parent / "vlm/validation" / (winner + ".jsonl"))
        ranked = read_jsonl(PUBLISHED / "validation/regions.jsonl")
        validate_predictions(map(json.dumps, ranked), expected_pairs(valid, set(ids)))
        for prediction, result in zip(model_rows, ranked, strict=True):
            self.assertEqual({k: result[k] for k in prediction}, prediction)
            regions = result["regions"]
            self.assertEqual(regions, sorted(regions, key=lambda r: -r["score"]))
            if prediction["decision"] != "detected":
                self.assertFalse(regions)
            elif not regions:
                self.assertIn("region_reason", result)
            for r in regions:
                self.assertGreaterEqual(r["score"], min_score)
                self.assertIn(r["text_source"], {"ocr", "generated_caption"})
        self.assertEqual(sum(map(len, thresholds.values())), 12)
        summary = json.loads((PUBLISHED / "validation/metrics.json").read_text())
        self.assertEqual(summary["verified"], release["validation_matching_rules"][str(release["training_match_iou"])])
        details = read_jsonl(PUBLISHED / "validation/localization.jsonl")
        self.assertEqual({(r["id"], r["cue"]) for r in details},
                         {(r["id"], cue) for r in valid for cue, label in r["cue_labels"].items() if label == 1})
        for r in details:
            self.assertEqual(r["hit"], r["top_iou"] is not None and r["top_iou"] >= .5)
            self.assertGreaterEqual(r["best_parser_iou"], r["top_iou"] or 0)

        data_dir = Path("dataset")
        ledger = data_dir / "contextdp-cache/coverage.csv"
        if ledger.is_file() and ledger.read_bytes() == (MANIFEST.parent / "cache/coverage.csv").read_bytes():
            candidates = load_regions(valid, data_dir, require_cache=True)
            self.assertEqual(evaluate(valid, candidates, model_rows, weights, min_score, set()),
                             (ranked, details, summary))


if __name__ == "__main__":
    unittest.main()
