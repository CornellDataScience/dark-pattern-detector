"""Embed OmniParser text/box records as padded, trainable 256-dimensional tokens."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from parse_ui import validate_elements


MINILM_CHECKPOINT = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def load_ui_record(path: str | Path) -> dict:
    """Read an elements.json export, preserving element order and text verbatim."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(record, dict)
            or not isinstance(record.get("sample_id"), str)
            or not record["sample_id"].strip()
            or not isinstance(record.get("elements"), list)):
        raise ValueError("Expected a nonempty sample_id and an elements list")
    validate_elements(record["elements"])
    return record


def load_ui_adapter() -> "UIEmbeddingAdapter":
    """Load the pinned MiniLM tokenizer and encoder using the Hugging Face cache."""
    tokenizer = AutoTokenizer.from_pretrained(
        MINILM_CHECKPOINT, revision=MINILM_REVISION
    )
    text_encoder = AutoModel.from_pretrained(
        MINILM_CHECKPOINT, revision=MINILM_REVISION
    )
    return UIEmbeddingAdapter(tokenizer, text_encoder)


class UIEmbeddingAdapter(nn.Module):
    """Map exported records to (tokens [B,N,256], boolean padding mask [B,N]).

    MiniLM stays frozen in evaluation mode. Its normalized, attention-masked mean
    embedding (384 values) is concatenated with normalized xyxy geometry (4 values)
    and projected by a trainable linear layer. N is the largest element count in
    the batch; True marks padding. Empty records use only the fusion image token.
    """

    def __init__(self, tokenizer, text_encoder: nn.Module) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder.requires_grad_(False)
        self.text_encoder.eval()
        self.projection = nn.Linear(384 + 4, 256)

    def train(self, mode: bool = True):
        super().train(mode)
        self.text_encoder.eval()
        return self

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Return frozen MiniLM rows in input order, before geometry or projection."""
        batches = []
        for start in range(0, len(texts), 128):
            inputs = self.tokenizer(texts[start:start + 128], padding=True, truncation=True,
                                    max_length=256, return_tensors="pt")
            inputs = {key: value.to(self.projection.weight.device) for key, value in inputs.items()}
            hidden = self.text_encoder(**inputs).last_hidden_state
            attention = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * attention).sum(1) / attention.sum(1).clamp_min(1)
            batches.append(F.normalize(pooled, p=2, dim=1))
        return torch.cat(batches) if batches else self.projection.weight.new_empty((0, 384))

    def forward(self, records: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode records from load_ui_record or parse_ui.export_elements."""
        if not records:
            raise ValueError("Provide at least one UI record")
        counts = [len(record["elements"]) for record in records]
        features = self.projection.weight.new_zeros(len(records), max(counts), 388)
        padding_mask = torch.ones(features.shape[:2], dtype=torch.bool,
                                  device=features.device)
        texts = [element["text"] for record in records for element in record["elements"]]
        if texts:
            embeddings = self.encode_texts(texts)
            offset = 0
            for row, (record, count) in enumerate(zip(records, counts)):
                if count:
                    features[row, :count, :384] = embeddings[offset:offset + count]
                    features[row, :count, 384:] = features.new_tensor(
                        [element["bbox"] for element in record["elements"]]
                    )
                    padding_mask[row, :count] = False
                    offset += count
        tokens = self.projection(features).masked_fill(padding_mask.unsqueeze(-1), 0)
        return tokens, padding_mask
