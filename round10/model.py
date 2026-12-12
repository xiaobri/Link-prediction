"""Count-preserving soft reranking of a wider pool of candidate-specific records."""
import torch
from torch import Tensor

from round9.model import PathRanker


def priorities(encoded: Tensor, valid: Tensor) -> Tensor:
    """Return nonnegative weights summing to the number of real records.

    Reuse the first encoded coordinate as a logit, so all three arms start
    with exactly the same weights. A finite sentinel keeps empty rows safe.
    """
    scores = encoded[..., 0].masked_fill(~valid, torch.finfo(encoded.dtype).min)
    count = valid.sum(-1, keepdim=True, dtype=encoded.dtype)
    return scores.softmax(dim=-1) * count


class EvidenceRanker(PathRanker):
    """The residual sees all records. Only the nonlinear messages compete."""

    def __init__(self, variant: str) -> None:
        if variant not in ("paths", "fixed", "rerank"):
            raise ValueError(variant)
        super().__init__("paths")
        self.variant = variant

    def aggregate(self, raw: Tensor) -> Tensor:
        if self.variant == "paths":
            return super().aggregate(raw[..., :4, :])
        if self.variant == "fixed":
            return super().aggregate(raw)
        z = raw.float() * self.units
        encoded = self.encoder(z)
        weights = priorities(encoded, raw[..., 0] != 0)
        return z.sum(dim=-2) + (encoded * weights.unsqueeze(-1)).sum(dim=-2)
