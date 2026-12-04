import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.score_contextdp_classification import cue_metrics
from scripts.train_contextdp_fusion import ABLATIONS, load_checkpoint


class ClassificationTests(unittest.TestCase):
    def test_abstention_penalties_frozen_decisions_and_tied_auc_scores(self):
        labels = np.array([1, 1, 1, 0, 0, 0])
        predictions = [{"score": score, "decision": decision} for score, decision in [
            (.4, "detected"), (.2, "not_detected"), (None, "insufficient_evidence"),
            (.4, "detected"), (.1, "not_detected"), (None, "insufficient_evidence")]]
        result = cue_metrics(labels, predictions)
        self.assertEqual([result[k] for k in ("tp", "fp", "fn", "tn")], [1, 2, 2, 1])
        self.assertEqual([result[k] for k in ("precision", "recall", "f1")], [1/3, 1/3, 1/3])
        self.assertEqual([result[k] for k in ("scored_positive", "scored_negative")], [2, 2])
        self.assertEqual(result["auroc"], .625)
        self.assertEqual(result["coverage"], 4/6)

    def test_auc_requires_two_scored_classes(self):
        abstain = {"score": None, "decision": "insufficient_evidence"}
        for prediction, coverage in ((abstain, 0), ({"score": .1, "decision": "not_detected"}, .5)):
            result = cue_metrics(np.array([1, 0]), [abstain, prediction])
            self.assertIsNone(result["auroc"])
            self.assertEqual(result["coverage"], coverage)
            self.assertEqual(result["precision"], 0)
            self.assertEqual(result["recall"], 0)
            self.assertEqual(result["f1"], 0)

    def test_validation_tables_match_frozen_decisions_and_selected_checkpoints(self):
        root = MANIFEST.parent
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        subprocess.run([sys.executable, "-m", "scripts.score_contextdp_classification",
                        "--output-dir", str(output)], check=True)
        for file in ("platforms.csv", "per_cue.csv"):
            self.assertEqual((output / file).read_bytes(), (root / "classification/validation" / file).read_bytes())
        with (output / "platforms.csv").open() as file:
            platforms = {(r["model"], r["platform"]): r for r in csv.DictReader(file)}
        self.assertEqual(len(platforms), 22)
        with (output / "per_cue.csv").open() as file:
            per_cue = list(csv.DictReader(file))
        self.assertEqual(len(per_cue), 132)
        self.assertEqual({(r["platform"], r["cue"]) for r in per_cue if r["status"] == "sparse"},
                         {("web", "ATTENTION DISTRACTION"), ("web", "HIGH DEMAND MESSAGE")})
        selection = json.loads((root / "fusion/selection.json").read_text())
        for omit in ABLATIONS:
            name = f"without_{omit}"
            config = json.loads((root / "ablations" / f"{name}.json").read_text())
            run = config["models"][name]
            self.assertEqual(config["architecture"], selection["selected_for_ablations"])
            self.assertEqual(config["training"], selection["training"])
            self.assertEqual(config["split_sha256"], selection["split_sha256"])
            best = max(run["epochs"], key=lambda e: (e["mean_macro_f1"], e["mean_coverage"]))
            self.assertEqual(run["epoch"], best["epoch"])
            checkpoint = root / "ablations" / run["checkpoint"]
            _, thresholds = load_checkpoint(checkpoint, config["architecture"], config["cues"], omit)
            self.assertEqual(thresholds, run["thresholds"])
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                load_checkpoint(checkpoint, config["architecture"], config["cues"])
            for platform, metrics in run["validation"].items():
                actual = platforms[name, platform]
                self.assertAlmostEqual(float(actual["macro_f1"]), metrics["macro_f1"])
                self.assertEqual(int(actual["scored"]), metrics["scored"])
                self.assertEqual(int(actual["pairs"]), metrics["pairs"])
            path = root / "ablations/validation" / f"{name}.jsonl"
            for row in map(json.loads, path.read_text().splitlines()):
                threshold = thresholds[row["id"].split(":")[0]][row["cue"]]
                self.assertEqual(row["decision"], "detected" if row["score"] >= threshold else "not_detected")


if __name__ == "__main__":
    unittest.main()
