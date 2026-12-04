# ContextDP classification on validation

Omitting the CLIP screenshot vector raised the transformer's macro-F1 from 0.4342 to 0.5340 on mobile and from 0.4680 to 0.4910 on web. On mobile, the largest per-cue gains were for GAMIFICATION (0.3333 to 0.6667, two positives) and NAGGING (0.4615 to 0.7368, eleven positives). ATTENTION DISTRACTION fell from 0.3333 to 0.1333, also with two positives. The same validation data selected the epochs and thresholds. [Per-cue results](validation/per_cue.csv)

| Method | Mobile macro-F1 | Web macro-F1 | Equal-platform mean |
| --- | ---: | ---: | ---: |
| OCR logistic regression | 0.4255 | 0.3986 | 0.4120 |
| Linear CLIP | 0.2800 | 0.2083 | 0.2441 |
| Parser geometry | 0.4525 | 0.3167 | 0.3846 |
| Majority control | 0.0000 | 0.0000 | 0.0000 |
| Dimensions control | 0.1792 | 0.3204 | 0.2498 |
| Pooled fusion MLP | 0.3526 | 0.5089 | 0.4308 |
| Full fusion transformer | 0.4342 | 0.4680 | 0.4511 |
| Transformer without image | **0.5340** | 0.4910 | 0.5125 |
| Transformer without text | 0.4099 | 0.4807 | 0.4453 |
| Transformer without geometry | 0.4515 | 0.4537 | 0.4526 |
| Frozen Qwen3-VL-2B | 0.4141 | **0.6909** | **0.5525** |

All eleven methods scored 340/340 supported pairs on 68 mobile screenshots and 217/217 on 31 web screenshots. Each platform's macro-F1 averages five eligible cues. Web ATTENTION DISTRACTION and HIGH DEMAND MESSAGE had one validation positive and 30 negatives each. They appear as sparse in the per-cue results and use the 0.50 fallback threshold. [Platform scores and coverage](validation/platforms.csv) · [Support, confusion counts, precision, recall, F1 and AUROC by cue](validation/per_cue.csv)

The scorer joins the saved decisions to reference labels by screenshot ID and cue. An abstained positive counts as a false negative and an abstained negative as a false positive. Coverage includes sparse cues. AUROC uses numeric scores and is blank if either scored class is missing. The per-cue table gives both reference and scored class counts. [Scoring protocol](../splits/README.md#thresholds-and-model-selection)

## Frozen ablations

Each run fit the selected transformer from scratch on all 299 training screenshots, using the seed, shuffle, optimizer and 16-epoch budget from the full fusion experiment. Each omitted feature block was zeroed before its trainable projection throughout training and inference. Without CLIP, the projected image token is a learned constant that pools the UI tokens. The text ablation omits all MiniLM embeddings, including OCR and generated captions. The geometry ablation omits all four normalized box coordinates while retaining the element sequence. A successful empty parse can use the image in the text and geometry ablations. The image ablation abstains on an empty parse. [Full fusion architecture and training settings](../fusion/README.md)

| Omitted feature | Selected epoch | Weights | Config, thresholds and epoch history | Validation scores and decisions |
| --- | ---: | --- | --- | --- |
| CLIP image vector | 10 | [Checkpoint](../ablations/checkpoints/without_image.pt) | [Configuration](../ablations/without_image.json) | [Predictions](../ablations/validation/without_image.jsonl) |
| MiniLM element text | 3 | [Checkpoint](../ablations/checkpoints/without_text.pt) | [Configuration](../ablations/without_text.json) | [Predictions](../ablations/validation/without_text.jsonl) |
| Element geometry | 8 | [Checkpoint](../ablations/checkpoints/without_geometry.pt) | [Configuration](../ablations/without_geometry.json) | [Predictions](../ablations/validation/without_geometry.jsonl) |

The parse and feature hashes matched the published cache for all 398 train and validation screenshots. The run used Python 3.11.15, PyTorch 2.15.0, scikit-learn 1.9.1 and four CPU threads. Reloading each checkpoint reproduced its validation prediction file byte for byte. A second fit reproduced every weight tensor, selection record and validation prediction. [Cache ledger](../cache/coverage.csv)

## Reproduce

To regenerate both validation tables from the eleven published prediction files, run from the repository root. This step needs only the checked-in data and the locked Python dependencies.

```sh
uv run --locked python -m scripts.score_contextdp_classification
diff -qr benchmark/contextdp/classification/validation dataset/contextdp-classification/validation
```

The scorer also accepts individual validation JSONL files as positional arguments. It checks each file against the full set of supported validation pairs before writing the tables.

To rerun frozen inference, prepare the screenshots and feature cache. The single-input baselines and controls also need the local estimators in `dataset/contextdp-baselines/models.pkl`. Fit them once with `uv run --locked python -m scripts.train_contextdp_baselines` if needed. The Qwen command uses the recorded MPS backend. Set `split` to the frozen partition name for the run. [Cache setup](../cache/README.md#rebuild) · [Baseline setup](../baselines/README.md#reproduce) · [VLM setup](../vlm/README.md#reproduce)

```sh
split=validation
uv run --locked python -m scripts.train_contextdp_baselines --predict-split "$split"
uv run --locked python -m scripts.train_contextdp_fusion --predict-split "$split"
for modality in image text geometry; do
  uv run --locked python -m scripts.train_contextdp_fusion --omit "$modality" --predict-split "$split"
done
uv run --locked --extra vlm python -m scripts.run_contextdp_vlm --device mps --predict-split "$split"
```

To train the three ablations again and compare their validation predictions and selection records, run

```sh
for modality in image text geometry; do
  uv run --locked python -m scripts.train_contextdp_fusion --omit "$modality"
  diff "benchmark/contextdp/ablations/without_$modality.json" "dataset/contextdp-ablations/without_$modality.json"
done
diff -qr benchmark/contextdp/ablations/validation dataset/contextdp-ablations/validation
```
