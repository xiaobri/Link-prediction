"""One pointwise scorer for all three event streams."""
import torch
from torch import Tensor, nn

from round5.run import network


class SharedRanker(nn.Module):
    """Use either global or source-conditioned mixtures of normalized clock responses."""

    def __init__(self, variant: str) -> None:
        super().__init__()
        if variant not in {"static", "adaptive"}:
            raise ValueError(variant)
        self.adaptive = variant == "adaptive"
        self.gate = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 128))
        self.register_buffer("prior", 3.0 * torch.eye(8))
        self.scorer = network(128)

    def kernels(self, context: Tensor) -> Tensor:
        # Same network and initialization for both arms. Biases learn the static mixtures.
        if not self.adaptive:
            context = torch.zeros_like(context)
        logits = self.gate(context).reshape(-1, 2, 8, 8)
        return (logits + self.prior).softmax(dim=-2)

    def mix(self, x: Tensor) -> Tensor:
        batch, candidates, _ = x.shape
        # Every row of the candidate set repeats the identical source context.
        weights = self.kernels(x[:, 0, 112:])
        decay = x[:, :, 64:96].reshape(batch, candidates * 4, 8)
        lag = x[:, :, 96:112].reshape(batch, candidates * 2, 8)
        mixed = torch.cat((x[:, :, :64],
                           torch.bmm(decay, weights[:, 0]).reshape(batch, candidates, 32),
                           torch.bmm(lag, weights[:, 1]).reshape(batch, candidates, 16),
                           x[:, :, 112:]), dim=-1)
        return mixed

    def forward(self, x: Tensor) -> Tensor:
        return self.scorer(self.mix(x)).squeeze(-1)
