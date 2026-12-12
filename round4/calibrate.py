"""Calibrate repeat probability without moving candidates within either group."""
import torch
from torch import Tensor


def repeat_inputs(scores: Tensor, x: Tensor, m: Tensor) -> tuple:
    old = x[..., 0] > 0
    total = old.sum(1).float()
    valid = (total > 0) & (total < scores.shape[1])
    # Finite sentinels also keep the one-group path free of NaNs.
    a = scores.masked_fill(~old, -1.e5)
    b = scores.masked_fill(old, -1.e5)
    la, lb = a.logsumexp(1), b.logsumexp(1)
    log_odds = torch.where(valid, la - lb, 0.)
    degree = x[..., 36].mean(1).expm1().clamp_min(0.)
    expected = (scores.shape[1] - 1) * degree / m
    excess = ((total - 1.).clamp_min(0.) / expected.clamp_min(1.e-5)).clamp_min(1.).log()
    last_target = (x[..., 38] > .5).any(1).float()
    raw = torch.stack([
        log_odds, total.log1p(), (total > 1).float(), excess, degree.log1p(),
        expected.log1p(), last_target, x[..., 10].mean(1), x[..., 12].mean(1),
        la - a.amax(1), lb - b.amax(1), x[..., 34].mean(1), x[..., 35].mean(1),
        x[..., 0].amax(1), x[..., 41].amax(1), (total > 1).float() * log_odds,
    ], 1)
    return old, valid, log_odds, raw


def design(raw: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    z = ((raw - mean) / std).clamp(-6., 6.)
    return torch.cat([torch.ones_like(z[:, :1]), z], 1)


@torch.no_grad()
def fit_gate(scores: Tensor, x: Tensor, m: Tensor) -> tuple:
    old, valid, offset, raw = repeat_inputs(scores, x, m)
    target = old[valid, 0].double()
    if len(target) < 32:
        return raw.new_zeros(raw.size(1)), raw.new_ones(raw.size(1)), raw.new_zeros(raw.size(1)+1)
    std, mean = torch.std_mean(raw[valid], dim=0)
    std = std.clamp_min(.1)
    z = design(raw[valid], mean, std).double()
    eye = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    w = z.new_zeros(z.size(1))
    # Shrink to the uncalibrated log odds if the calibration fold is uninformative.
    for _ in range(16):
        p = torch.sigmoid(offset[valid] + z @ w)
        grad = z.T @ (p - target) / len(z) + .003 * w
        h = z.T @ ((p * (1. - p))[:, None] * z) / len(z) + .003 * eye
        step = torch.linalg.solve(h, grad)
        w -= step / step.norm().clamp_min(1.)
    return mean, std, w.float()


def adjust(scores: Tensor, x: Tensor, m: Tensor, gate: tuple) -> Tensor:
    old, valid, _, raw = repeat_inputs(scores, x, m)
    mean, std, w = gate
    delta = design(raw, mean, std) @ w
    return scores + old * torch.where(valid, delta, 0.)[:, None]
