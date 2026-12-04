# ContextDP evidence localization

Qwen3-VL-2B-Instruct is the release detector. It had the highest unrounded mean of web and mobile validation macro-F1 across the six eligible models, 0.552506. The runner-up was the fusion transformer at 0.451104. Both scored all 557 supported screenshot–cue pairs. The release record pins the Qwen checkpoint revision, image and OCR recipe, cue order, decision thresholds, parser, layout proposal recipe, and region weights. [Release record and all six comparisons](release.json) · [Detector recipe](../vlm/recipe.json) · [Thresholds](../vlm/thresholds.json) · [Selection protocol](../splits/README.md#thresholds-and-model-selection)

## Validation results

On the same 99 screenshots, the original and expanded candidate sets used identical Qwen scores and decisions. Each annotated positive screenshot–cue pair contributes once. A top-region hit requires a detected cue and a first-ranked box that overlaps any reference for that cue at IoU ≥ 0.50. Candidate coverage is the fraction of positive pairs with **any** candidate at that IoU, regardless of detection or rank. [Original counts and rates](https://github.com/CornellDataScience/dark-pattern-detector/blob/4a04e68b835afb9eec453fdea8ec3f96680284e5/benchmark/contextdp/localization/validation/metrics.json) · [New counts and rates](validation/metrics.json) · [Per-pair overlaps](validation/localization.jsonl)

| Platform | Positive pairs | Cue detected | With a region, before → after | Top-region recall, before → after | Candidate coverage, before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mobile | 39 | 25 | 9 → 15 | 1 → 5 (2.6% → 12.8%) | 6 → 30 (15.4% → 76.9%) |
| Web | 21 | 19 | 8 → 12 | 5 → 7 (23.8% → 33.3%) | 7 → 17 (33.3% → 81.0%) |
| **Total** | **60** | **44** | **17 → 27** | **6 → 12 (10.0% → 20.0%)** | **13 → 47 (21.7% → 78.3%)** |

On mobile, 20 of the 25 detected positives had a qualifying candidate. The ranker selected one first for three DEFAULT CHOICE and two NAGGING pairs. All five were new hits. The previous mobile hit moved below the IoU cutoff when the ranker chose a padded version of its label. Web gained four hits and lost two. Across all 129 cue detections, the ranker returned 92 regions for 32 detections. [Ranked regions for all 557 pairs](validation/regions.jsonl)

## Training and matching

The candidate list starts with merged OmniParser elements and raw EasyOCR regions in parser order. Duplicate box, text, and text-source triples keep the first parser ID. The layout pass pads OCR labels, joins neighboring elements on a line, and splits groups at the widest empty horizontal or vertical strip. On mobile, a row can span a label and a control at opposite edges. Each new box encloses its members with a margin of 0.35 times their median height on all sides, clipped to the screenshot. Grouping uses merged elements when available and falls back to raw OCR. Mean candidates per validation screenshot rose from 37.8 to 91.7 on mobile and from 69.7 to 170.5 on web. [Candidate generator](../../../scripts/contextdp_proposals.py)

Each platform and cue has a class-balanced logistic regression fitted on candidates from the 299 training screenshots. The ranker hashes normalized geometry, log₂ size bins, text provenance, and word unigrams and bigrams into 4,096 columns. Layout candidates also supply their proposal type, log₂ member count bin, and separate features for member icon captions. A training candidate is positive if it meets the matching IoU against any reference for that cue. We tried the original two training thresholds, 0.25 and 0.50. Both localized seven web and five mobile pairs on validation. The existing tie rule selected **0.50**. Evaluation used IoU ≥ 0.50 throughout. [Ranker and scorer](../../../scripts/contextdp_regions.py) · [Results for both matching rules](release.json)

For each detected cue, return regions with a ranker score of at least 0.50 in descending score order. Equal scores retain candidate order. Each region carries its unrounded original-pixel `bbox_xyxy`, text, and `text_source`. Derived regions include the original parser entries in `member_ids`. Their displayed text uses the members' OCR when available and generated captions otherwise. A detection keeps its screenshot-level score when no region qualifies. [Frozen weights](ranker.npz) · [Training and validation run](../../../scripts/localize_contextdp.py)

## Mapped examples

The overlay command draws the top prediction in blue and the cue's annotations in pink on the original screenshot. These are the first validation hits on each platform in split order. Display coordinates below are rounded to the nearest pixel.

| Screenshot and cue | Top region in original pixels (x₁, y₁, x₂, y₂) | What the overlay shows | IoU |
| --- | --- | --- | ---: |
| `web:0` · ACTIVITY MESSAGE · 1367 × 822 | `padded:5` · [1051, 170, 1308, 204] | The padded label encloses “people are looking at this listing now” beside the eye icon. [Original web image](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation_dataset/web/images/droom.in.png) | 0.7913 |
| `mobile:206` · DEFAULT CHOICE · 1080 × 1920 | `padded:3` · [96, 750, 984, 853] | The padded first line of the marketing opt-in clears the cutoff. The annotation includes the checkbox and all three lines. [Original mobile image](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation_dataset/mobile/images/12733.jpg) | 0.5167 |

With the original images under `dataset/`, render both examples from the published predictions. Open `web.png` and `mobile.png` under `dataset/contextdp-localization/examples/`.

```sh
uv run --locked python -m scripts.localize_contextdp --render-examples
```

On `mobile:323`, the original top box covered only “Enable notifications” (IoU 0.2153). The new top box, `row:19`, joins the label and its switch (0.7037). On `web:8`, the best countdown candidate improved from 0.0674 to 0.8098, but the first-ranked box covered a product listing and had zero overlap. [Ranked boxes](validation/regions.jsonl) · [Per-pair overlaps](validation/localization.jsonl)

## Reproduce and use the frozen release

Run from the repository root with the pinned screenshots and parser cache. The 398 development parser records matched the published SHA-256 ledger. Refitting reproduced the release record and weights byte for byte. The following command runs the frozen detector and ranker together. The recorded backend was MPS. [Cache setup](../cache/README.md#rebuild) · [VLM environment](../vlm/README.md#reproduce)

```sh
uv run --locked --extra vlm python -m scripts.localize_contextdp --predict-split validation --device mps
diff -qr benchmark/contextdp/localization/validation dataset/contextdp-localization/validation
```

For the held-out study, run the same frozen pipeline on the test partition. It writes scored regions, per-positive localization outcomes, and metrics under `dataset/contextdp-localization/test/`, with unresolved source identities reported separately by platform.

```sh
uv run --locked --extra vlm python -m scripts.localize_contextdp --predict-split test --device mps
```

To repeat detector selection, ranker training, and validation matching from the six published prediction files, run

```sh
uv run --locked python -m scripts.localize_contextdp --fit
cmp benchmark/contextdp/localization/ranker.npz dataset/contextdp-localization/ranker.npz
diff -u benchmark/contextdp/localization/release.json dataset/contextdp-localization/release.json
```

For single-screenshot integration, `load_release()` returns the verified Qwen recipe, thresholds keyed by platform and cue, region weights, and minimum region score. Use `FrozenVLM` with the recipe and the platform's cue order. Build candidates with `parser_regions(parser_output, platform=platform, size=image.size)`. Pass those candidates, the detector decisions, and the original image size to `attach_regions()`. A saved benchmark parse already carries the platform in its sample ID and the original image dimensions.
