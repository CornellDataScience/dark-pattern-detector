# ContextDP evidence localization

Qwen3-VL-2B-Instruct is the release detector. It had the highest unrounded mean of web and mobile validation macro-F1 across the six eligible models, 0.552506. The runner-up was the fusion transformer at 0.451104. Both scored all 557 supported screenshot–cue pairs. The release record pins the Qwen checkpoint revision, image and OCR recipe, cue order, decision thresholds, parser, and region weights. [Release record and all six comparisons](release.json) · [Detector recipe](../vlm/recipe.json) · [Thresholds](../vlm/thresholds.json) · [Selection protocol](../splits/README.md#thresholds-and-model-selection)

## Validation results

Each annotated positive screenshot–cue pair contributes once. A hit requires the cue to be detected and its highest-ranked region to overlap any reference box for that cue at IoU ≥ 0.50. A missing prediction, abstention, missed cue, or detection without a region counts as a miss. The parser ceiling counts pairs for which **any** raw OCR or merged element box reaches 0.50, regardless of the detector or ranker. [Per-pair overlaps](validation/localization.jsonl) · [Counts and rates](validation/metrics.json)

| Platform | Positive pairs | Cue detected | Detection with a region | Top-region hits | Parser ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web | 21 | 19 | 8 | 5/21 (23.8%) | 7/21 (33.3%) |
| Mobile | 39 | 25 | 9 | 1/39 (2.6%) | 6/39 (15.4%) |
| **Total** | **60** | **44** | **17** | **6/60 (10.0%)** | **13/60 (21.7%)** |

Across positive and negative screenshots, the detector made 129 cue detections. The ranker returned 38 supporting regions for 23 detections. The other 106 have an empty region list. The prediction file preserves each detector score and decision and identifies each returned box by parser list and zero-based index. [Ranked regions for all 557 pairs](validation/regions.jsonl)

## Training and matching

The ranker considers the merged OmniParser elements followed by raw EasyOCR regions. Duplicate box, text, and text-source triples keep the first parser ID. Each candidate has normalized center and size, log₂ width and height bins, OCR or generated-caption provenance, and lowercased word unigrams and bigrams with digit runs normalized to zero. The ranker hashes these features into 4,096 columns. Each platform and cue has its own class-balanced L2 logistic regression fitted on boxes from the 299 training screenshots. A positive training example is a parser box that overlaps any training reference for that cue at the candidate matching IoU. All other boxes for that supported cue are negatives. [Ranker and scorer](../../../scripts/contextdp_regions.py)

We compared training matches at IoU ≥ 0.25 and ≥ 0.50. The evaluation IoU stayed at 0.50. The first rule localized five web pairs and one mobile pair on validation. The stricter rule localized three web pairs and one mobile pair. The frozen rule, **0.25**, maximized the equal-platform mean of top-region recall. Ties favor the stricter training match. Web ATTENTION DISTRACTION had no qualifying training region even at 0.25.

For each detected cue, return regions with a ranker score of at least 0.50 in descending score order. Equal scores retain parser order. Each region carries its unrounded original-pixel `bbox_xyxy`, text, and `text_source` (`ocr` or `generated_caption`). A detection keeps its screenshot-level score when no region qualifies. [Frozen weights](ranker.npz) · [Training and validation run](../../../scripts/localize_contextdp.py)

## Mapped examples

The overlay command draws the top prediction in blue and the cue's annotations in pink on the original screenshot. These are the first validation hits on each platform in split order. Display coordinates below are rounded to the nearest pixel.

| Screenshot and cue | Top region in original pixels (x₁, y₁, x₂, y₂) | What the overlay shows | IoU |
| --- | --- | --- | ---: |
| `web:0` · ACTIVITY MESSAGE · 1367 × 822 | `elements:5` · [1058, 177, 1301, 197] | The OCR box encloses “people are looking at this listing now” beside the eye icon. [Original web image](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation_dataset/web/images/droom.in.png) | 0.6279 |
| `mobile:202` · DEFAULT CHOICE · 1080 × 1920 | `elements:22` · [5, 790, 745, 890] | The OCR box covers “Enable Notifications.” The reference spans the label and the checked On control to its right. [Original mobile image](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation_dataset/mobile/images/12415_GItLyhQ.jpg) | 0.5184 |

With the original images under `dataset/`, render both examples from the published predictions. Open `web.png` and `mobile.png` under `dataset/contextdp-localization/examples/`.

```sh
uv run --locked python -m scripts.localize_contextdp --render-examples
```

On `web:8`, Qwen detected a countdown. The best overlap available anywhere in the parse was 0.0674. The scorer counted the pair as a miss. [Validation predictions](validation/regions.jsonl)

```json
{"id":"web:8","cue":"COUNTDOWN TIMER","score":0.9999997615814209,"decision":"detected","regions":[],"region_reason":"no_supporting_region"}
```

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

For single-screenshot integration, `load_release()` returns the verified Qwen recipe, thresholds keyed by platform and cue, region weights, and minimum region score. Use `FrozenVLM` with the recipe and the platform's cue order. Pass the resulting decisions, `parser_regions(parser_output)`, and original image size to `attach_regions()`. The function needs only the screenshot's predictions and parser output at inference.
