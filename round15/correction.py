"""Listwise correction using candidate scores and removable diffusion mass."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
import torch
from torch import Tensor

RIDGE = 0.001
EPS = 1e-8
GRID = tuple(i/50 for i in range(51))
CONTROL = ("log_p", "log_q", "log_equal", "p_nonzero", "p", "q", "p_gap",
           "q_gap", "direction", "age", "age_x_direction", "p_gap_x_direction",
           "q_gap_x_direction")
MARGIN = ("protected_gap", "protected_gap_x_direction")
ROUTES = ("survival", "diversity", "survival_x_direction", "diversity_x_direction")
NAMES = CONTROL + MARGIN + ROUTES
SIZES = {"calibration": len(CONTROL), "margin": len(CONTROL+MARGIN), "flow": len(NAMES)}
ARMS = ("ppr", "sum8", "equal", "fixed", "age", "tuned_age",
        "half_switch", "protected_switch", *SIZES)


def rr(scores: Tensor) -> Tensor:
    """Last dimension is candidates. Rank the observed destination including ties."""
    pos, neg = scores[..., :1], scores[..., 1:]
    return 1. / (1. + (neg > pos).sum(-1).double() + .5 * (neg == pos).sum(-1))


def divide(x: Tensor, y: Tensor) -> Tensor:
    return x / torch.where(y > 0, y, 1.)


def gap(scores: Tensor, loss: Tensor | None = None) -> Tensor:
    """Candidate versus strongest rival, relative to the best score.

    Tied maxima see each other as the rival. No index enters the comparison.
    """
    best, second = scores.topk(2, dim=1).values.split(1, dim=1)
    competitor = torch.where(scores == best, second, best)
    net = scores if loss is None else scores - loss
    return divide(net - competitor, best)


@dataclass
class Panel:
    raw: Tensor
    logits: Tensor
    p: Tensor
    q: Tensor
    age: Tensor
    empty: Tensor
    protected: Tensor
    survival: Tensor
    diversity: Tensor


def panel(flow: Tensor, logits: Tensor, age: Tensor) -> Panel:
    if (flow.shape != (*logits.shape, 3) or age.shape != logits.shape
            or logits.ndim != 2 or logits.shape[1] < 2):
        raise ValueError("Inconsistent candidate arrays")
    raw, largest, squares = flow.double().unbind(-1)
    logits = logits.double()
    mass = raw.sum(1, keepdim=True)
    p = divide(raw, mass)
    q = logits.softmax(dim=1)
    # Zero diffusion is different from fully redundant diffusion.
    survival = torch.where(raw > 0, 1. - divide(largest, raw), 0.).clamp(0., 1.)
    diversity = torch.where(raw > 0, 1. - divide(squares, raw.square()), 0.).clamp(0., 1.)
    return Panel(raw, logits, p, q, age.double(), mass == 0, gap(raw, largest), survival, diversity)


def mixture(data: Panel, temporal: float | Tensor, use_age: bool = False) -> Tensor:
    """Interpolate list probabilities. A zero-mass row falls back to Sum8."""
    w = torch.as_tensor(temporal, dtype=data.p.dtype, device=data.p.device)
    if use_age:
        # Multiply the grid odds by the candidate's endpoint-age odds.
        a = data.age
        num = w * a
        w = torch.where(w == 1., 1., divide(num, num + (1.-w)*(1.-a)))
    return torch.where(data.empty, data.q, (1.-w)*data.p + w*data.q)


def fixed_mixture(data: Panel, weight: float, use_age: bool = False) -> Tensor:
    if weight == 1.:
        return data.q
    if weight == 0.:
        return torch.where(data.empty, data.q, data.p)
    return mixture(data, weight, use_age)


def select_weight(data: Panel, use_age: bool) -> float:
    """Maximize validation MRR with ties broken toward the smaller temporal weight."""
    grid = data.p.new_tensor(GRID).view(-1, 1, 1)
    values = []
    for subgrid in grid.split(4):
        scores = mixture(data, subgrid, use_age)
        scores = torch.where(subgrid == 1., data.q, scores)
        values.append(rr(scores).mean(1))
    return GRID[int(torch.cat(values).argmax().item())]


def features(data: Panel) -> Tensor:
    """Nested corrections share all score, margin, age and disagreement controls."""
    p, q = data.p, data.q
    delta = divide(q - p, q + p)
    pg, qg = gap(p), gap(q)
    b, s, h = data.protected, data.survival, data.diversity
    items = ((p + EPS).log(), (q + EPS).log(), (.5*(p+q) + EPS).log(),
             (p > 0).double(), p, q, pg, qg, delta, data.age, data.age * delta,
             pg * delta, qg * delta, b, b * delta, s, h, s * delta, h * delta)
    return torch.stack(items, dim=-1)


def solve(x: Tensor, offset: Tensor, names: tuple[str, ...] = NAMES) -> dict:
    """Convex conditional log likelihood with a fixed quadratic penalty."""
    n, k, d = x.shape
    flat = x.reshape(n * k, d).contiguous()

    def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
        w = torch.as_tensor(coef, device=x.device)
        z = offset + (flat @ w).reshape(n, k)
        lp = z.log_softmax(-1)
        loss = -lp[:, 0].mean() + (.5 * RIDGE) * w.dot(w)
        prob = lp.exp()
        prob[:, 0] -= 1.
        grad = (flat.T @ prob.flatten()) / n + RIDGE*w
        return loss.item(), grad.cpu().numpy()

    fit = minimize(objective, np.zeros(d), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-7, "ftol": 1e-12, "maxiter": 400, "maxcor": 25})
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError(f"Calibration failed: {fit.message}")
    return dict(coef=dict(zip(names[:d], fit.x.tolist(), strict=True)), loss=float(fit.fun),
                iterations=int(fit.nit), max_gradient=float(np.abs(fit.jac).max()))


def fit_validation(data: Panel) -> dict:
    weight, age_weight = (select_weight(data, a) for a in (False, True))
    x = features(data)
    offset = (fixed_mixture(data, weight) + EPS).log()
    models = {k: solve(x[..., :d], offset) for k, d in SIZES.items()}
    return dict(fixed=weight, age=age_weight, models=models, ridge=RIDGE, grid=GRID)


def score(data: Panel, fit: dict) -> dict[str, Tensor]:
    # Direct branches and the equal mixture exactly match the previous scorers.
    equal = torch.where(data.empty, data.logits, .5 * (data.p + data.q))
    fixed = fixed_mixture(data, fit["fixed"])
    certified = data.protected.amax(1, keepdim=True) > 0.
    outputs = dict(ppr=data.raw, sum8=data.logits, equal=equal, fixed=fixed,
                   age=fixed_mixture(data, .5, True), tuned_age=fixed_mixture(data, fit["age"], True),
                   half_switch=torch.where(data.p.amax(1, keepdim=True) > .5, data.raw, equal),
                   protected_switch=torch.where(certified, data.raw, equal))
    x = features(data)
    offset = (fixed + EPS).log()
    for key, size in SIZES.items():
        coef = fit["models"][key]["coef"]
        w = x.new_tensor([coef[k] for k in NAMES[:size]])
        outputs[key] = offset + x[..., :size] @ w
    return outputs
