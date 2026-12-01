# ContextDP screenshot baselines

We trained three single-input baselines and two controls on 299 screenshots (96 web and 203 mobile). Each method scored all 557 supported validation pairs across 31 web screenshots (217 pairs) and 68 mobile screenshots (340 pairs).

| Method | Web macro-F1 | Mobile macro-F1 | Mean of platforms | Validation predictions |
| --- | ---: | ---: | ---: | --- |
| OCR logistic regression | 0.3986 | 0.4255 | 0.4120 | [OCR JSONL](validation/ocr.jsonl) |
| Linear CLIP | 0.2083 | 0.2800 | 0.2441 | [CLIP JSONL](validation/clip.jsonl) |
| Parser geometry | 0.3167 | 0.4525 | 0.3846 | [Geometry JSONL](validation/geometry.jsonl) |
| Majority control | 0.0000 | 0.0000 | 0.0000 | [Majority JSONL](validation/majority.jsonl) |
| Dimensions control | 0.3204 | 0.1792 | 0.2498 | [Dimensions JSONL](validation/dimensions.jsonl) |

Macro-F1 averages five eligible cues per platform. Web ATTENTION DISTRACTION and HIGH DEMAND MESSAGE each had one validation positive, so their predictions are included with the sparse-cue threshold of 0.50. Threshold selection and these scores use the same validation set. [Per-cue support](../splits/counts.csv) · [Frozen thresholds](thresholds.json) · [Scoring protocol](../splits/README.md#thresholds-and-model-selection)

All 32 training and seven validation web screenshots with a width of 2,400 pixels had at least one positive cue. The dimensions control reached 0.3204 web macro-F1 using only screenshot width and height.

## Model inputs and fitting

Each method fits a separate binary classifier per platform and supported cue. Within a platform, the classifiers share the feature transformation fitted on usable training screenshots. The three logistic regressions use L2 regularization, `C=1`, and the `lbfgs` solver with a 1,000-iteration limit and seed 42.

- OCR concatenates the raw EasyOCR regions in extraction order and uses the text baseline's word unigram and bigram TF-IDF pipeline.
- CLIP standardizes the 512 coordinates of the frozen ViT-B/32 screenshot vector using the training mean and standard deviation.
- Geometry uses the merged parser box count and the mean and population standard deviation of each box's normalized center x, center y, width, height, and area. The classifier standardizes those 11 features on training data.
- Majority scores a cue as one when more than half of its platform's training screenshots have the cue and zero otherwise. Every supported cue had a negative training majority.
- Dimensions fits a decision tree to decoded width and height in pixels, with maximum depth 3, minimum leaf size 5, and seed 42. It learns its split points from training images.

OCR and geometry abstain on failed parses. Each also checks its own required input for empty text or zero boxes. Dimensions and CLIP require a decodable image matching the manifest, and CLIP verifies the cached vector's screenshot ID, image digest, and encoder revision. An abstention preserves the screenshot–cue row with a null score and reason. [Cache format](../cache/README.md#inputs-for-model-training)

## Reproduce

From the repository root, prepare the screenshots and feature cache using the cache instructions. The run used Python 3.11.15 and the locked scikit-learn 1.9.1 environment on CPU. [Cache rebuild commands](../cache/README.md#rebuild)

```sh
uv run --locked python -m scripts.train_contextdp_baselines
uv run --locked python -m scripts.train_contextdp_baselines --predict-split validation
diff -u benchmark/contextdp/baselines/thresholds.json dataset/contextdp-baselines/thresholds.json
diff -qr benchmark/contextdp/baselines/validation dataset/contextdp-baselines/validation
```

The first command writes the fitted estimators, transformations, cue order, and thresholds together in `dataset/contextdp-baselines/models.pkl`. The second reloads that local checkpoint and writes the named split's predictions. Both commands check every output file against the frozen IDs and platform cue masks. A fresh fit reproduced the published thresholds and all five validation files byte for byte on the audited cache. Reloading the checkpoint also reproduced all five files.
