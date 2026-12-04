import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.score_contextdp_classification import score_model
from scripts.score_contextdp_study import STUDY, screenshot_decision


class HeldOutStudyTests(unittest.TestCase):
    def test_validation_support_still_gates_held_out_macro(self):
        def split(labels):
            return [{"id": f"{platform}:{i}", "platform": platform, "cue_labels": {"cue": label}}
                    for platform in ("web", "mobile") for i, label in enumerate(labels)]

        training = split([1, 1, 0, 0])
        validation = split([1, 0, 0, 0])
        test = split([1, 1, 0, 0])
        decisions = {(r["id"], "cue"): {"score": 0.8, "decision": "detected"} for r in test}
        platforms, cues = score_model("example", decisions, training, validation, test=test)
        self.assertTrue(all(r["macro_f1"] is None and r["pairs"] == 4 for r in platforms))
        self.assertTrue(all(r["status"] == "sparse" and r["positive"] == 2 for r in cues))

    def test_partial_screenshot_decisions(self):
        self.assertEqual(screenshot_decision({"insufficient_evidence", "detected"}), "detected")
        self.assertEqual(screenshot_decision({"insufficient_evidence", "not_detected"}), "insufficient_evidence")
        self.assertEqual(screenshot_decision({"not_detected"}), "no_detected_cue")

    def test_published_tables_and_source_denominators(self):
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        subprocess.run([sys.executable, "-m", "scripts.score_contextdp_study", "--output-dir", str(output)], check=True)
        for name in ("joined.jsonl", "platforms.csv", "per_cue.csv", "web_width.csv", "localization.csv", "screenshots.csv"):
            self.assertEqual((output / name).read_bytes(), (STUDY / "test" / name).read_bytes(), name)
        joined = list(map(json.loads, (output / "joined.jsonl").read_text().splitlines()))
        self.assertEqual(len({(r["id"], r["cue"]) for r in joined}), 585)
        self.assertEqual(len({r["id"] for r in joined}), 103)
        self.assertTrue(all(len(r["models"]) == 11 for r in joined))
        with (output / "localization.csv").open() as file:
            positives = {(r["source_status"], r["platform"]): int(r["positives"]) for r in csv.DictReader(file)}
        self.assertEqual(positives, {("verified", "web"): 20, ("verified", "mobile"): 39,
                                     ("unverified", "web"): 2, ("unverified", "mobile"): 2})


if __name__ == "__main__":
    unittest.main()
