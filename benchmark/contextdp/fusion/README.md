# ContextDP multimodal detectors

The transformer at epoch 5 was selected for the modality ablations. Both models trained on the same 299 screenshots (96 web and 203 mobile). Each scored all 557 supported screenshot–cue pairs across 31 web and 68 mobile validation screenshots.

The three retrained transformer ablations and all baseline comparisons are available in the [classification validation report](../classification/README.md).

| Model | Selected epoch | Web macro-F1 | Mobile macro-F1 | Mean of platforms | Weights | Validation predictions |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Pooled MLP | 8 | 0.5089 | 0.3526 | 0.4308 | [Checkpoint](checkpoints/pooled_mlp.pt) | [Scores and decisions](validation/pooled_mlp.jsonl) |
| Transformer | 5 | 0.4680 | 0.4342 | **0.4511** | [Checkpoint](checkpoints/transformer.pt) | [Scores and decisions](validation/transformer.jsonl) |

The selection metric gives web and mobile equal weight. Each platform's macro-F1 averages five eligible cues. Web ATTENTION DISTRACTION and HIGH DEMAND MESSAGE each had one validation positive and used the sparse-cue threshold of 0.50. Epoch and threshold selection used these same validation images. The selection record contains both split checksums, the ten output cues in order, the thresholds for each platform, and every epoch's unrounded selection metrics. [Selection record](selection.json) · [Scoring protocol](../splits/README.md#thresholds-and-model-selection)

## Inputs and fitting

Each model receives one frozen 512-dimensional CLIP vector for the screenshot. For each merged parser element, the model concatenates its frozen 384-dimensional MiniLM vector with its four normalized xyxy coordinates and learns a 388-to-256 linear projection. Element order follows the cached parse. Both models retain all elements, mask padding, and train their own image projection and prediction head. [Feature cache and encoder revisions](../cache/README.md#inputs-for-model-training)

- The pooled MLP applies ReLU to the UI tokens and averages over valid elements. It concatenates that mean with the 256-dimensional ReLU-projected image and uses a 256-unit ReLU hidden layer followed by ten cue logits. An empty parse contributes a zero UI vector.
- The transformer prepends a learned linear projection of the screenshot to the UI tokens. One 256-dimensional encoder layer uses eight attention heads, a 512-unit feed-forward block, and dropout of 0.1. A linear head on the image token returns ten cue logits. For an empty parse the image token is the entire sequence.

Training used AdamW for 16 epochs with seed 42, batch size 16, learning rate 0.0005 and weight decay 0.01. Each architecture received the same seeded shuffle. The loss averages binary cross-entropy over platform-supported targets. Each cue's positive weight is its negative-to-positive count ratio on usable training examples. Inference applies a sigmoid to each logit. A failed parse, an invalid image or a stale feature file yields an abstention for each supported cue.

After each epoch, eligible platform–cue thresholds were fitted on validation using the protocol's 0.05 grid. The experiment ranked epochs by the unrounded mean of the platform macro-F1s, then by mean platform coverage, keeping the earliest tied epoch. Both models reached 100% coverage.

## Reproduce

Prepare the screenshots and feature cache from the repository root. The recorded run used Python 3.11.15, PyTorch 2.15.0, and four CPU threads on an Apple M5 Pro. The 398 training and validation parse and feature file hashes matched the published cache ledger. [Cache rebuild commands](../cache/README.md#rebuild) · [Per-image hashes](../cache/coverage.csv)

To score the validation split with the published checkpoints and compare both JSONL files, run

```sh
uv run --locked python -m scripts.train_contextdp_fusion --predict-split validation
diff -qr benchmark/contextdp/fusion/validation dataset/contextdp-fusion/validation
```

The inference command also accepts `train` and `test` as split names. It checks the checkpoint's architecture, cue order and preprocessing against the benchmark and loads the saved weights and thresholds. Each output file passes the split's ID and cue coverage check before it is written.

To refit on train, repeat epoch selection on validation, and reload those locally fitted weights, run

```sh
uv run --locked python -m scripts.train_contextdp_fusion
uv run --locked python -m scripts.train_contextdp_fusion --predict-split validation \
  --checkpoint-dir dataset/contextdp-fusion/checkpoints --output-dir dataset/contextdp-fusion-reload
diff -u benchmark/contextdp/fusion/selection.json dataset/contextdp-fusion/selection.json
diff -qr benchmark/contextdp/fusion/validation dataset/contextdp-fusion-reload/validation
```

The replay criterion on the audited inputs is an absolute score difference of at most `1e-6` for each ID and cue, with identical decisions. Reloading the published checkpoints gave a maximum difference of **0** for both models. A second fit from scratch reproduced both state dictionaries, the selection record, and both validation files. The fusion tests also check this tolerance through the inference command when the published cache is present. [Fusion tests](../../../tests/test_contextdp_fusion.py)
