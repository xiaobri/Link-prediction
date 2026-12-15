"""Share an encoder across path witnesses. Only the placement of pooling differs."""
import torch
from torch import Tensor, nn

from round5.run import network
from round8.model import SharedRanker


def aggregate_records(raw: Tensor, units: Tensor, encoder: nn.Module, per_path: bool) -> Tensor:
    """Keep the same linear residual in both pooling orders and both backbones."""
    z = raw.float() * units
    total = z.sum(dim=-2)
    if per_path:
        return total + encoder(z).sum(dim=-2)
    return total + encoder(total)


class PathRanker(SharedRanker):
    def __init__(self, variant: str) -> None:
        if variant not in {"pooled", "paths"}:
            raise ValueError(variant)
        super().__init__("adaptive")
        self.per_path = variant == "paths"
        # No biases, so zero padding contributes exactly zero even after learning.
        self.encoder = nn.Sequential(nn.Linear(16, 32, bias=False), nn.SiLU(),
                                     nn.Linear(32, 16, bias=False))
        self.register_buffer("units", 1 / torch.tensor(
            [255, 24, 24, 160, 96, 96, 24, 160, 24, 160, 24, 160, 24, 160, 48, 160],
            dtype=torch.float32))
        self.scorer = network(144)

    def aggregate(self, raw: Tensor) -> Tensor:
        return aggregate_records(raw, self.units, self.encoder, self.per_path)

    def forward(self, x: Tensor, paths: Tensor) -> Tensor:
        mixed = torch.cat((self.mix(x), self.aggregate(paths)), -1)
        return self.scorer(mixed).squeeze(-1)
