import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch

from fusion_model import CachedFusionClassifier
from parse_ui import PARSER_RECIPE
from scripts.cache_contextdp import Screenshot, encoder_recipe, feature_metadata
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import SPLITS
from scripts.train_contextdp_fusion import (
    ABLATIONS, ARCHITECTURES, PUBLISHED, Sample, batch_inputs, load_checkpoint, load_inputs, masked_loss,
    predict_scores, write_predictions,
)
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


class FusionTrainingTests(unittest.TestCase):
    def test_padding_empty_ui_and_platform_masked_gradients_for_both_heads(self):
        torch.manual_seed(42)
        targets = torch.tensor([[1., float("nan"), 0.], [0., 1., float("nan")]])
        samples = [Sample(f"mobile:{i}", y, (torch.randn(512), torch.randn(i * 3, 388)), None)
                   for i, y in enumerate(targets)]
        elements, images, mask = batch_inputs(samples)
        for name in ARCHITECTURES:
            with self.subTest(architecture=name):
                model = CachedFusionClassifier(name, 3).eval()
                logits = model(elements.masked_fill(mask.unsqueeze(-1), 1000), images, mask)
                single = torch.cat([model(*batch_inputs([s])) for s in samples])
                torch.testing.assert_close(logits, single, atol=1e-6, rtol=1e-5)
                self.assertEqual(logits.shape, targets.shape)
                logits.retain_grad()
                masked_loss(logits, targets, torch.tensor([2., 1., 3.])).backward()
                self.assertTrue((logits.grad[targets.isnan()] == 0).all())
                self.assertTrue((logits.grad[targets.isfinite()] != 0).all())
                for parameter in model.parameters():
                    self.assertTrue(parameter.grad.isfinite().all())
                    self.assertGreater(parameter.grad.norm().item(), 0.)

    def test_parse_feature_alignment_empty_inputs_and_failed_rows(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shot = Screenshot("web:1", root / "image.png", (10, 20))
        Image.new("RGB", shot.size).save(shot.path)
        digest = hashlib.sha256(shot.path.read_bytes()).hexdigest()
        row = {"id": shot.id, "image_sha256": digest, "image_path": shot.path.name, "width": 10, "height": 20}
        cache = root / "contextdp-cache"
        parse = shot.artifact(cache, "parses", ".json")
        feature = shot.artifact(cache, "features", ".npz")
        parse.parent.mkdir(parents=True)
        feature.parent.mkdir(parents=True)
        element = {"text": "cart", "bbox": [0.1, 0.2, 0.3, 0.4], "source": "box_yolo_content_yolo"}
        record = {"sample_id": shot.id, "image_sha256": digest, "size": shot.size, "parser": PARSER_RECIPE,
                  "device": "cpu", "status": "ok", "reason": None, "ocr": [], "elements": [element]}

        def encode():
            parse.write_text(json.dumps(record))
            parse_sha = hashlib.sha256(parse.read_bytes()).hexdigest()
            metadata = feature_metadata(shot, digest, parse_sha, encoder_recipe())
            np.savez(feature, metadata=json.dumps(metadata), clip=np.ones(512, dtype=np.float32),
                     minilm=np.ones((len(record["elements"]), 384), dtype=np.float32))

        encode()
        (image, ui), reason = load_inputs(row, root)
        self.assertIsNone(reason)
        torch.testing.assert_close(image, torch.ones(512))
        torch.testing.assert_close(ui[0, :384], torch.ones(384))
        torch.testing.assert_close(ui[0, 384:], torch.tensor(element["bbox"]))
        for omitted in ("image", "text", "geometry"):
            (clip, elements), reason = load_inputs(row, root, omitted)
            self.assertIsNone(reason)
            for before, after, block in ((image, clip, "image"), (ui[:, :384], elements[:, :384], "text"),
                                         (ui[:, 384:], elements[:, 384:], "geometry")):
                torch.testing.assert_close(after, torch.zeros_like(before) if block == omitted else before)
        element["text"] = "basket"
        parse.write_text(json.dumps(record))
        self.assertEqual(load_inputs(row, root), (None, "missing_or_invalid_features"))
        record.update(status="empty", reason="no_regions", elements=[])
        parse.write_text(json.dumps(record))
        self.assertEqual(load_inputs(row, root), (None, "missing_or_invalid_features"))
        encode()
        inputs, reason = load_inputs(row, root)
        self.assertEqual(inputs[1].shape, (0, 388))
        self.assertEqual(load_inputs(row, root, "image"), (None, "no_regions"))
        for omitted in ("text", "geometry"):
            self.assertIsNone(load_inputs(row, root, omitted)[1])
        record.update(status="failed", reason="bad crop")
        parse.write_text(json.dumps(record))
        failed = load_inputs(row, root)
        self.assertEqual(failed, (None, "parser_failed"))
        samples = [Sample("web:1", torch.tensor([0., torch.nan]), inputs, reason),
                   Sample("web:2", torch.tensor([1., torch.nan]), *failed)]
        scores = predict_scores(CachedFusionClassifier("transformer", 2), samples, 2)
        self.assertTrue(np.isfinite(scores[0]).all())
        path = root / "results.jsonl"
        write_predictions(path, samples, scores, ["A", "B"], {"web": {"A": .5}}, {("web:1", "A"), ("web:2", "A")})
        first, second = map(json.loads, path.read_text().splitlines())
        self.assertEqual(first["score"], scores[0, 0])
        self.assertEqual((second["score"], second["decision"], second["reason"]),
                         (None, "insufficient_evidence", "parser_failed"))

    def test_published_checkpoints_and_decisions_reproduce_the_selection(self):
        result = json.loads((PUBLISHED / "selection.json").read_text())
        manifest = {r["id"]: r["cue_labels"] for r in map(json.loads, MANIFEST.read_text().splitlines())}
        train = (SPLITS / "train.txt").read_text().splitlines()
        valid = (SPLITS / "validation.txt").read_text().splitlines()
        expected = expected_pairs(map(json.loads, MANIFEST.read_text().splitlines()), set(valid))
        self.assertEqual((len(valid), len(expected)), (99, 557))
        means = {}
        for name in ARCHITECTURES:
            run = result["models"][name]
            path = PUBLISHED / run["checkpoint"]
            _, thresholds = load_checkpoint(path, name, result["cues"])
            self.assertEqual(thresholds, run["thresholds"])
            with self.assertRaisesRegex(ValueError, "cue order"):
                load_checkpoint(path, name, result["cues"][::-1])
            lines = (PUBLISHED / "validation" / f"{name}.jsonl").read_text().splitlines()
            validate_predictions(lines, expected)
            decisions = {}
            for row in map(json.loads, lines):
                key, cue = row["id"], row["cue"]
                detected = row["score"] >= thresholds[key.split(":")[0]][cue]
                self.assertEqual(row["decision"], "detected" if detected else "not_detected")
                decisions[key, cue] = detected
            platform_f1s = []
            for platform, supported in thresholds.items():
                training_ids = [k for k in train if k.startswith(platform + ":")]
                valid_ids = [k for k in valid if k.startswith(platform + ":")]
                f1s = []
                for cue in supported:
                    targets = [manifest[k][cue] for k in valid_ids]
                    train_targets = [manifest[k][cue] for k in training_ids]
                    if min(labels.count(v) for labels in (targets, train_targets) for v in (0, 1)) >= 2:
                        f1s.append(f1_score(targets, [decisions[k, cue] for k in valid_ids], zero_division=0))
                    else:
                        self.assertEqual(supported[cue], .5)
                platform_f1s.append(np.mean(f1s))
                self.assertAlmostEqual(platform_f1s[-1], run["validation"][platform]["macro_f1"])
            means[name] = np.mean(platform_f1s)
            best = max(run["epochs"], key=lambda epoch: (epoch["mean_macro_f1"], epoch["mean_coverage"]))
            self.assertEqual(run["epoch"], best["epoch"])
            self.assertAlmostEqual(means[name], best["mean_macro_f1"])
        self.assertEqual(max(ARCHITECTURES, key=means.get), result["selected_for_ablations"])

    def test_frozen_cli_replays_published_validation_on_the_audited_cache(self):
        ledger = Path("dataset/contextdp-cache/coverage.csv")
        if not ledger.is_file() or ledger.read_bytes() != (MANIFEST.parent / "cache/coverage.csv").read_bytes():
            self.skipTest("Requires the published ContextDP feature cache")
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        subprocess.run([sys.executable, "-m", "scripts.train_contextdp_fusion", "--predict-split", "validation",
                        "--output-dir", str(output)], check=True)
        for omit in ABLATIONS:
            subprocess.run([sys.executable, "-m", "scripts.train_contextdp_fusion", "--omit", omit,
                            "--predict-split", "validation", "--output-dir", str(output)], check=True)

        def by_pair(path):
            return {(r["id"], r["cue"]): r for r in map(json.loads, path.read_text().splitlines())}

        published = {name: PUBLISHED for name in ARCHITECTURES}
        published.update({f"without_{omit}": MANIFEST.parent / "ablations" for omit in ABLATIONS})
        for name, directory in published.items():
            file = Path("validation") / f"{name}.jsonl"
            actual, expected = by_pair(output / file), by_pair(directory / file)
            self.assertEqual(actual.keys(), expected.keys())
            for key, row in expected.items():
                self.assertEqual(actual[key]["decision"], row["decision"], key)
                self.assertAlmostEqual(actual[key]["score"], row["score"], delta=1e-6, msg=key)


if __name__ == "__main__":
    unittest.main()
