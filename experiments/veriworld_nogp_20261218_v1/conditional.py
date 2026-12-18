"""Conditional acquisition scores using pre-report features and inner OOF labels.

V is the simulated squared CDF displacement and U = sup + sdown is
the simulated absolute CRPS gain. For measured displacement A and signed
gain d the simulator's coherence assumption implies E[d-A | X] = 0.

1. Fit E[A | X] = V exp(f beta) by penalized quasi-Poisson regression.
   A is continuous. Only the log mean and quasi-score are used.
2. Estimate E[d-A | X] = U f gamma by a regularized moment equation.
   Neither calibration divides by an observed individual displacement.

The score for quota b is signed + (r(X)-b) absolute. Here r is a proxy for
training support based on ridge leverage. The extra upside preference
(1-b) r and loss aversion b (1-r) are prespecified heuristics. They do
not imply that a budget-varying gate is optimal for expected CRPS.
"""
import math

import torch


BUDGETS = (.10, .25, .50, .75)
_BASE = "pt delay age available lnn rare glu gap bc iqr med risk entropy disp explain spread".split()
_FORBIDDEN = set("A delta blind read y panel ell lag end prop freshness bridge6".split())


def _design(x, z, w, simulation):
    if simulation:
        v0 = (w @ x["V"].double()).clamp_min(1.e-12)

    def matrix(batch):
        cols = [batch[k].double() for k in _BASE]
        if simulation:
            v = batch["V"].double()
            sms = batch["sms"].double()
            cols.extend((torch.log1p(v / v0), batch["MI"].double(),
                         batch["conf"].double(), batch["spos"].double(),
                         sms / (v + sms + 1.e-12),
                         batch["srise"].double() / (v + 1.e-12),
                         batch["sright"].double() / (v + 1.e-12)))
        return torch.stack(cols, 1)

    train = matrix(x)
    mean = w @ train
    scale = (w @ (train - mean).square()).sqrt().clamp_min(1.e-9)

    def basis(a):
        features = ((a - mean) / scale).clamp(-3., 3.)
        return torch.cat((torch.ones_like(features[:, :1]), features), 1)

    return basis(train), basis(matrix(z))


def _penalty(f):
    ridge = 2. * torch.eye(f.shape[1], dtype=f.dtype, device=f.device)
    ridge[0, 0] = .1
    return ridge


def _support(f, h, w):
    """A held-out row with training-average leverage has support 1/2."""
    gram = (f.T * w) @ f
    system = gram + _penalty(f)
    mean = torch.linalg.solve(system, gram).trace()
    leverage = (h * torch.linalg.solve(system, h.T).T).sum(1)
    return mean / (mean + leverage)


def _displacement(f, h, w, a, v, held_v):
    # Penalized quasi-score, normalized by the average observed and
    # simulated mass. Limit each Newton step to one training log unit.
    penalty = _penalty(f) * (.5 * (w @ (a + v))).clamp_min(1.e-12)
    beta = f.new_zeros(f.shape[1])
    for _ in range(16):
        mu = v * (f @ beta).exp()
        info = (f.T * (w * mu)) @ f + penalty
        grad = f.T @ (w * (a - mu)) - penalty @ beta
        step = torch.linalg.solve(info, grad)
        beta = beta + step / (f @ step).abs().amax().clamp_min(1.)
    # Bound extrapolation to a factor of eight in either direction.
    return held_v * (h @ beta).clamp(-math.log(8.), math.log(8.)).exp()


def _moment(f, h, w, exposure, target):
    mass = w * exposure
    system = (f.T * mass) @ f + mass.sum().clamp_min(1.e-12) * _penalty(f)
    return h @ torch.linalg.solve(system, (f.T * w) @ target)


def _gate(center, absolute, support):
    # Minimal projection onto E|d| >= |E d| makes both expected tails
    # nonnegative. Fixed preference is the mean over the four quotas.
    absolute = torch.maximum(absolute, center.abs())
    b = center.new_tensor(BUDGETS)[:, None]
    return center[None] + (support[None] - b) * absolute[None]


def _fixed(scores):
    return scores.mean(0, keepdim=True).expand_as(scores)


def _without_simulation(x, z, w):
    """Fit directly on signed and absolute gains using only analytic inputs."""
    f, h = _design(x, z, w, False)
    d = x["delta"].double()
    targets = torch.stack((d, d.abs()), 1)
    signed, absolute = _moment(f, h, w, torch.ones_like(w), targets).T
    return _gate(signed, absolute, _support(f, h, w))


def _absolute(batch):
    return batch["sup"].double() + batch["sdown"].double()


@torch.no_grad()
def predict(x, z):
    """Return float64 scores [budget, held-out row] on the input device."""
    if _FORBIDDEN.intersection(z):
        raise ValueError("Held-out outcomes and future target times are forbidden")
    w = x["wt"].double()
    w = w / w.sum()
    no_sim = _without_simulation(x, z, w)

    f, h = _design(x, z, w, True)
    support = _support(f, h, w)
    v, held_v = x["V"].double(), z["V"].double()
    a, d = x["A"].double(), x["delta"].double()
    u, held_u = _absolute(x), _absolute(z)
    displacement = _displacement(f, h, w, a, v, held_v)
    signed = displacement + held_u * _moment(f, h, w, u, d - a)
    full = _gate(signed, held_u, support)
    scores = dict(full=full, no_sim=no_sim, fixed=_fixed(full), neither=_fixed(no_sim),
                  raw=_gate(held_v, held_u, support),
                  stage1=_gate(displacement, held_u, support))
    if not torch.isfinite(torch.stack(list(scores.values()))).all():
        raise FloatingPointError("Nonfinite conditional score")
    return scores
