"""Calibrate the directional component of a shared-reader CRPS update.

The only non-predictable input A is measured on inner cross-fitted records.
All held-out scores use pre-report information, including simulated disagreement.
"""
import torch
import joint as j


def _grid(law, gs):
    u, w = j.gauss(96)
    t = (u / (1 - u)).log().expand(len(law[0]), -1)
    p = j.cdf(law, t).clamp(1e-14, 1 - 1e-14)
    return p, [j.invcdf(j.marginal(g), p) for g in gs], w / (1 - u).square()


def _conditional(gs, r, bounds):
    # Match joint.conditional's marginal quantile bridge and evidence weights.
    c, ll = [], []
    for g, cut in zip(gs, bounds):
        w, m, s, logp, _ = j.posterior(g, r)
        cdf = torch.special.ndtr((cut[:, None, :, None] - m[:, :, None]) / s[:, None, None])
        c.append((w[:, :, None] * cdf).sum(-1))
        ll.append(logp)
    logits = torch.stack(ll, -1)
    probs = (logits - logits.logsumexp(-1, keepdim=True)).exp()
    avg = sum(f * probs[:, :, k, None] for k, f in enumerate(c))
    var = sum((f - avg).square() * probs[:, :, k, None] for k, f in enumerate(c))
    return avg, var


@torch.no_grad()
def augment(t, a, training):
    """Return raw D on every split, plus realized displacement A only on inner OOF."""
    gs = t["gs"]
    p, bounds, wt = _grid(t["law"], gs)
    unif = j.uniform(512, 5, 5839)
    dis = torch.zeros_like(p[:, 0])
    val = torch.zeros_like(dis)
    for g in gs:
        panels, _ = j.draw_panel(g, unif)
        for r in panels.split(128, dim=1):
            post, var = _conditional(gs, r, bounds)
            dis += (var @ wt).sum(1)
            val += ((post - p[:, None]).square() @ wt).sum(1)
    denom = len(gs) * len(unif)
    torch.testing.assert_close(val / denom, t["x"]["V"], rtol=2e-7, atol=2e-10)
    fields = {"dis": dis / denom}
    if training:
        if "blind" not in t or "read" not in t:
            raise ValueError("Only use recorded panels on inner OOF training packs")
        from large import _load, FULL
        tasks, order, _, _ = _load(FULL)
        r = (j.td(tasks["B"]["panel"][order[t["ix"]]]) - t["mu"]) / t["sd"]
        post = j.conditional(gs, r[:, None], bounds)[0][:, 0]
        fields["A"] = (post - p).square() @ wt
    for v in fields.values():
        assert v.shape == (len(t["ix"]),) and v.dtype == torch.float64 and v.is_cuda
        assert torch.isfinite(v).all() and (v >= 0).all()
    return fields


def _positive_median(x, w):
    keep = (x > 0) & (w > 0)
    if not keep.any():
        return x.new_tensor(1.)
    v, idx = x[keep].sort()
    wt = w[keep][idx]
    k = (wt.cumsum(0) < .5 * wt.sum()).long().sum().clamp_max(len(v) - 1)
    return v[k].clamp_min(1e-12)


def predict(x, d, w, te):
    """Learn kappa=1+phi beta from inner OOF only, score V (2 kappa - 1)."""
    tau = _positive_median(x["ell"], w)
    v0 = _positive_median(x["V"], w)

    def basis(z):
        v = z["V"]
        return torch.stack((torch.log1p(z["ell"].clamp_min(0) / tau),
                            z["dis"] / (v + z["dis"] + 1e-12),
                            torch.log1p(v / v0)), 1)
    base = basis(x)
    mu = w @ base
    sd = (w @ (base - mu).square()).sqrt().clamp_min(1e-8)

    def design(z):
        return torch.cat((torch.ones_like(z["V"])[:, None], (basis(z) - mu) / sd), 1)
    phi = design(x)
    A = x["A"]
    # Fit the projection of the observation residual onto the update direction.
    # For A = ||F1-F0||^2 and gain d, <Z-F0,F1-F0> = (d+A)/2.
    # The prior kappa=1 corresponds to the coherent model gain V.
    penalty = .1 * (w @ A).clamp_min(1e-12)
    gram = (phi.T * (w * A)) @ phi
    rhs = phi.T @ (.5 * w * (d - A))
    coef = torch.linalg.solve(gram + penalty * torch.eye(len(rhs), device=d.device, dtype=d.dtype), rhs)
    ans = te["V"] * (1 + 2 * (design(te) @ coef))
    assert ans.shape == te["V"].shape and ans.isfinite().all()
    return ans


@torch.enable_grad()
def smoke(t):
    """Check conditional equivalence and local autograd on simulated reports."""
    gs = [{k: v[:2] for k, v in g.items()} for g in t["gs"]]
    law = tuple(v[:2] for v in t["law"])
    p, bounds, wt = _grid(law, gs)
    r = j.draw_panel(gs[0], j.uniform(8, 5, 5839))[0].detach().requires_grad_(True)
    post, var = _conditional(gs, r, bounds)
    with torch.no_grad():
        torch.testing.assert_close(post, j.conditional(gs, r, bounds)[0], atol=1e-10, rtol=1e-9)
    loss = (((post - p[:, None]).square() + var) @ wt).mean()
    grad, = torch.autograd.grad(loss, r)
    assert grad.is_cuda and grad.dtype == torch.float64 and grad.isfinite().all() and grad.abs().sum() > 0
    return True

