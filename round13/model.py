"""Pool byte records exactly before evaluating a single nonlinear message."""
import torch
from torch import Tensor, nn

from round9.model import PathRanker


def pack(raw: Tensor) -> Tensor:
    """Eight uint8 records sum to at most 2040, exactly representable in fp16."""
    if raw.dtype != torch.uint8 or raw.shape[-2:] != (8, 16):
        raise ValueError("Expected eight 16-byte records")
    return raw.sum(-2, dtype=torch.float32).half()


def compress(total: Tensor, encoder: nn.Module, mode: str) -> Tensor:
    if mode == "sum8":
        return total + encoder(total)
    if mode != "mean8":
        raise ValueError(mode)
    count = total[..., :1].round()
    return total + count * encoder(total / count.clamp_min(1))


class CompressedRanker(PathRanker):
    """Same initialization and state dict as Wide, using one packed vector."""

    def __init__(self, mode: str) -> None:
        if mode not in ("mean8", "sum8"):
            raise ValueError(mode)
        super().__init__("pooled")
        self.mode = mode

    def aggregate(self, raw: Tensor) -> Tensor:
        if raw.ndim != 3 or raw.shape[-1] != 16:
            raise ValueError("Expected packed records per candidate")
        return compress(raw.float() * self.units, self.encoder, self.mode)
