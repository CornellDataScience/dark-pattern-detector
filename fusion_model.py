"""Fuse frozen CLIP screenshot features with embedded OmniParser UI elements.

Dependencies: torch, transformers, pillow (install with ``uv sync --locked``).
Run: ``uv run python fusion_model.py --image dataset/web/images/knockaround.com.png
--elements dataset/parsed/web-6/elements.json``.
The demo uses real screenshot/UI inputs and a demonstration target.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from ui_encoder import MINILM_CHECKPOINT, MINILM_REVISION, load_ui_adapter, load_ui_record


CLIP_CHECKPOINT = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def load_clip_encoder() -> tuple[CLIPImageProcessor, CLIPVisionModelWithProjection]:
    """Load matching checkpoint preprocessing and frozen vision weights on CPU."""
    processor = CLIPImageProcessor.from_pretrained(
        CLIP_CHECKPOINT, revision=CLIP_REVISION
    )
    encoder = CLIPVisionModelWithProjection.from_pretrained(
        CLIP_CHECKPOINT, revision=CLIP_REVISION
    )
    encoder.requires_grad_(False)
    encoder.eval()
    return processor, encoder


@torch.no_grad()
def encode_images(images, processor, encoder) -> torch.Tensor:
    """Return one frozen, projected CLIP row per RGB screenshot, in input order."""
    encoder.eval()
    inputs = processor(images=images, return_tensors="pt")
    return encoder(**inputs).image_embeds


def extract_image_features(
    image_path: str | Path,
    processor: CLIPImageProcessor,
    encoder: CLIPVisionModelWithProjection,
) -> torch.Tensor:
    """Return projected CLIP features [1,512], preserving the source image file."""
    with Image.open(image_path) as image:
        return encode_images([image.convert("RGB")], processor, encoder)


class FusionClassifier(nn.Module):
    """Fuse UI tokens [B,N,256] and screenshot features [B,512] into per-cue logits.

    ui_padding_mask is boolean [B,N], with True marking ignored UI tokens.
    The prepended image token is always valid, including for empty UI records.
    """

    def __init__(self, num_cues: int = 1) -> None:
        super().__init__()
        self.image_projection = nn.Linear(512, 256)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            batch_first=True,
        )
        self.classifier = nn.Linear(256, num_cues)

    def forward(
        self, ui_tokens: torch.Tensor, image_features: torch.Tensor,
        ui_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        image_token = self.image_projection(image_features).unsqueeze(1)
        tokens = torch.cat((image_token, ui_tokens), dim=1)
        padding_mask = None
        if ui_padding_mask is not None:
            if (ui_padding_mask.dtype != torch.bool
                    or ui_padding_mask.shape != ui_tokens.shape[:2]):
                raise ValueError("ui_padding_mask must be boolean with shape [B,N]")
            image_mask = torch.zeros((tokens.shape[0], 1), dtype=torch.bool,
                                     device=tokens.device)
            padding_mask = torch.cat((image_mask, ui_padding_mask), dim=1)
        encoded = self.transformer(tokens, src_key_padding_mask=padding_mask)
        return self.classifier(encoded[:, 0])


class PooledFusionMLP(nn.Module):
    """Combine the mean of the valid UI tokens with a projected screenshot."""

    def __init__(self, num_cues: int) -> None:
        super().__init__()
        self.image_projection = nn.Linear(512, 256)
        self.classifier = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, num_cues))

    def forward(self, ui_tokens: torch.Tensor, image_features: torch.Tensor,
                ui_padding_mask: torch.Tensor) -> torch.Tensor:
        counts = (~ui_padding_mask).sum(1, keepdim=True).clamp_min(1)
        pooled = ui_tokens.relu().masked_fill(ui_padding_mask.unsqueeze(-1), 0).sum(1) / counts
        image = self.image_projection(image_features).relu()
        return self.classifier(torch.cat((image, pooled), dim=1))


class CachedFusionClassifier(nn.Module):
    """Train the UI projection and fusion head on frozen CLIP, MiniLM and xyxy inputs."""

    def __init__(self, architecture: str, num_cues: int) -> None:
        super().__init__()
        self.ui_projection = nn.Linear(384 + 4, 256)
        head = {"pooled_mlp": PooledFusionMLP, "transformer": FusionClassifier}[architecture]
        self.fusion = head(num_cues)

    def forward(self, elements: torch.Tensor, image_features: torch.Tensor,
                padding_mask: torch.Tensor) -> torch.Tensor:
        return self.fusion(self.ui_projection(elements), image_features, padding_mask)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Screenshot path")
    parser.add_argument("--elements", type=Path, required=True,
                        help="OmniParser elements.json for this screenshot")
    args = parser.parse_args()
    try:
        record = load_ui_record(args.elements)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    processor, encoder = load_clip_encoder()
    image_features = extract_image_features(args.image, processor, encoder)
    assert image_features.shape == (1, 512)
    assert torch.isfinite(image_features).all()
    assert not image_features.requires_grad

    torch.manual_seed(42)
    model = FusionClassifier()
    ui_adapter = load_ui_adapter()
    ui_tokens, ui_padding_mask = ui_adapter([record])
    logits = model(ui_tokens, image_features, ui_padding_mask)
    assert logits.shape == (1, 1) and torch.isfinite(logits).all()

    # This target checks the computation graph; it is not a screenshot annotation.
    target = torch.ones(1, 1)
    loss = nn.BCEWithLogitsLoss()(logits, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    classifier_grad_norm = model.classifier.weight.grad.norm().item()
    assert classifier_grad_norm > 0
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in ui_adapter.projection.parameters())
    ui_projection_grad_norm = ui_adapter.projection.weight.grad.norm().item()
    if record["elements"]:
        assert ui_projection_grad_norm > 0
    assert not encoder.training
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    assert all(parameter.grad is None for parameter in encoder.parameters())
    assert not ui_adapter.text_encoder.training
    assert all(not parameter.requires_grad and parameter.grad is None
               for parameter in ui_adapter.text_encoder.parameters())

    print(json.dumps({
        "checkpoint": CLIP_CHECKPOINT,
        "revision": CLIP_REVISION,
        "image": str(args.image),
        "sample_id": record["sample_id"],
        "image_features_shape": list(image_features.shape),
        "ui_tokens_shape": list(ui_tokens.shape),
        "ui_tokens_source": str(args.elements),
        "ui_padding_mask_shape": list(ui_padding_mask.shape),
        "text_checkpoint": MINILM_CHECKPOINT,
        "text_revision": MINILM_REVISION,
        "logits_shape": list(logits.shape),
        "logits": logits.detach().tolist(),
        "demonstration_target": target.tolist(),
        "loss": loss.item(),
        "classifier_gradient_norm": classifier_grad_norm,
        "ui_projection_gradient_norm": ui_projection_grad_norm,
        "clip_frozen_without_gradients": True,
        "minilm_frozen_without_gradients": True,
        "checks_passed": True,
    }, indent=2))


if __name__ == "__main__":
    main()
