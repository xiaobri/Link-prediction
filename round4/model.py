"""Single graph ranker, with sampling correction estimated from an unordered list."""
import torch
from torch import Tensor

from torch import nn


def loss(scores: Tensor) -> Tensor:
    return torch.logsumexp(scores, dim=1) - scores[:, 0]


def normalize(x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    return ((x - mean) / std).clamp(-8, 8)


def backbone(width: int) -> nn.Module:
    return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Dropout(.1), nn.Linear(64, 32),
                         nn.SiLU(), nn.Linear(32, 1))


def densities(x: Tensor) -> Tensor:
    """Proposal densities relative to uniform on past destinations."""
    return torch.cat([torch.ones_like(x[..., :1]), x[..., 34:36].exp()], -1)


def log_inclusion(relative: Tensor, support: Tensor, draws: Tensor | float) -> Tensor:
    # Poissonized inclusion at a given draw budget, approximate for unique negatives.
    mass = relative * (draws / support[:, None])
    return (-torch.expm1(-mass)).clamp_min(1.e-12).log()


def proposal_offset(q: Tensor, weights: Tensor, support: Tensor) -> Tensor:
    relative = (q * weights[:, None, :]).sum(-1)
    return log_inclusion(relative, support, q.shape[1] - 1)


def infer_mixture(q: Tensor, raw: Tensor, support: Tensor, downweight: bool = True) -> tuple:
    """Estimate proposal mixture with no query label, positive index or sampler metadata."""
    k = q.shape[1] - 1
    w = q.new_full((len(q), 3), 1. / 3.)
    draws = q.new_full((len(q), 1), float(k))
    for _ in range(20):
        joint = q * w[:, None, :]
        relative = joint.sum(-1).clamp_min(1.e-8)
        log_pi = log_inclusion(relative, support, draws)
        # A set contains one positive. Reduce the influence of a likely true link.
        neg = 1. - (raw - log_pi).softmax(1) if downweight else k / (k + 1.)
        # Estimated draw multiplicity compensates for duplicates omitted by the sampler.
        multiplicity = (draws / support[:, None]) * relative / log_pi.exp()
        mass = multiplicity * neg
        counts = (joint * (mass / relative)[..., None]).sum(1)
        w = (counts + .1) / (counts.sum(1, keepdim=True) + .3)
        draws = mass.sum(1, keepdim=True).clamp(k, 8 * k)
    return w, proposal_offset(q, w, support)


def train(x: Tensor, seed: int, offset: Tensor | None = None) -> tuple:
    torch.manual_seed(seed)
    std, mean = torch.std_mean(x.flatten(0, 1), dim=0)
    std = std.clamp_min(.03)
    net = backbone(x.shape[-1]).to(x.device)
    features = normalize(x, mean, std)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01, fused=True)
    for _ in range(10):
        for rows in torch.randperm(len(x), device=x.device).split(512):
            logits = net(features[rows]).squeeze(-1)
            if offset is not None:
                logits = logits - offset[rows]
            cost = loss(logits).mean()
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
    return net.eval(), mean, std


def predict(net: tuple, x: Tensor) -> Tensor:
    fn, mean, std = net
    return fn(normalize(x, mean, std)).squeeze(-1)
