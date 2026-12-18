"""Two-moment calibration for blind BHB panel acquisition.

Write H = F_after - F_before, Z = the realized step CDF, A = ||H||^2,
and d = CRPS_before - CRPS_after. Then d = 2 <Z-F_before,H> - A.
V simulates E[A|X] using only pre-report inputs X. On inner OOF examples
we estimate the following conditional ratios by ridge moment equations.

    q = E[A-V|X] / E[A+V|X]
    r = E[d-A|X] / E[A|X]             (= 2 * (kappa - 1))
    t = E[|d|-A|X] / E[A|X]

The displacement estimate is V*(1+q)/(1-q). Multiplication by (1+r)
gives signed value. Multiplication by (1+t) gives absolute gain, projected
to be at least the magnitude of signed value. Both use observed OOF A
in the fit. No individual example is divided by its displacement.

At budget b, weights on expected positive gain and loss are 1.5-b and
0.5+b, respectively. Tight quotas emphasize upside, broad quotas emphasize
avoiding losses. This prespecified asymmetric preference is a heuristic.
Only b=0.5 corresponds exactly to the fitted conditional mean CRPS gain.

Run python -B mechanistic.py for synthetic checks on the available device.
"""
import torch


BUDGETS = (.10, .25, .50, .75)
_BASE = "pt delay age available lnn glu gap bc iqr med risk entropy disp explain spread".split()


def _design(x, z, w, sim, gp):
    # Analytic marginal summaries stay available in the no-simulation arm.
    keys = list(_BASE)
    if sim:
        keys.extend(("V", "MI", "conf"))
    if gp:
        keys.append("mt")

    def columns(u):
        return torch.stack([u[key] for key in keys], 1).double()

    a, b = columns(x), columns(z)
    mu = w @ a
    sd = (w @ (a - mu).square()).sqrt().clamp_min(1.e-9)

    def transform(matrix):
        # Bound leverage, especially for previously unseen history extremes.
        h = ((matrix - mu) / sd).clamp(-3., 3.)
        return torch.cat((torch.ones_like(h[:, :1]), h), 1)

    return transform(a), transform(b)


def _moments(f, h, w, mass, target):
    """Project E[target|X]/E[mass|X] with a weak intercept and stronger slope prior."""
    exposure = w * mass
    penalty = torch.eye(f.shape[1], dtype=f.dtype, device=f.device) * 2.
    penalty[0, 0] = .1
    gram = (f.T * exposure) @ f
    system = gram + exposure.sum().clamp_min(1.e-12) * penalty
    return h @ torch.linalg.solve(system, (f.T * w) @ target)


@torch.no_grad()
def score(x, z, sim=True, gp=True, adaptive=True):
    """Return [budget, held-out window] float64 scores on the input device."""
    if {"delta", "blind", "read", "panel", "y"}.intersection(z) or (sim and "A" in z):
        raise ValueError("Evaluation outcomes are forbidden")
    w = x["wt"].double()
    w = w / w.sum()
    d = x["delta"].double()
    f, h = _design(x, z, w, sim, gp)
    gains = torch.stack((d, d.abs()), 1)
    if sim:
        a, v = x["A"].double(), x["V"].double()
        q = _moments(f, h, w, a + v, a - v).clamp(-.8, .8)
        # The ratio cap bounds the displacement adjustment to [1/9, 9].
        magnitude = z["V"].double() * (1. + q) / (1. - q)
        adjustment = _moments(f, h, w, a, gains - a[:, None])
        fitted = magnitude[:, None] * (1. + adjustment)
    else:
        # Direct OOF moments with the same ridge, covariates and gate,
        # dropping all simulation terms, offsets and realized displacements.
        fitted = _moments(f, h, w, torch.ones_like(w), gains)

    signed, absolute = fitted.T
    absolute = torch.maximum(absolute, signed.abs())
    b = w.new_tensor(BUDGETS)
    if not adaptive:
        b = b.mean().expand_as(b)
    out = signed[None] + (.5 - b[:, None]) * absolute[None]
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite CRPS acquisition score")
    return out


def _smoke():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    i = torch.arange(1, 49, dtype=torch.float64, device=device)
    x = {k: (i * (j+1)).sin() for j, k in enumerate(_BASE)}
    x.update(wt=1./(i % 4+1), V=i/500., MI=i.sqrt()/30.,
             conf=i/(i+10.), dis=i*0.+.02, mt=1./i)
    z = {k: v[:7].clone() for k, v in x.items()}
    x.update(A=x["V"], delta=x["V"])
    # Exact coherent special case. The direction correction is identically zero.
    torch.testing.assert_close(score(x, z)[2], z["V"])
    x.update(A=x["V"] * (1. + .5*i.cos()), delta=i.sin()/10.)
    for sim in (False, True):
        for gp in (False, True):
            raw = score(x, z, sim, gp)
            assert raw.shape == (4, 7) and raw.dtype == torch.float64 and raw.device == i.device
            fixed = score(x, z, sim, gp, adaptive=False)
            torch.testing.assert_close(fixed, raw.mean(0).expand_as(raw))
            omit = set() if sim else {"V", "MI", "dis", "conf", "A"}
            if not gp:
                omit.add("mt")
            tx, tz = [{k: v for k, v in u.items() if k not in omit} for u in (x, z)]
            assert torch.equal(raw, score(tx, tz, sim, gp))
            # Held-out weights and other held-out rows cannot alter an individual score.
            one = {k: v[:1] for k, v in tz.items() if k != "wt"}
            torch.testing.assert_close(raw[:, :1], score(tx, one, sim, gp))
    print("Passed synthetic calibration, gate, omission and row-independence checks on", device)


if __name__ == "__main__":
    _smoke()
