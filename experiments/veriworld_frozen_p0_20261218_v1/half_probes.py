"""Exploratory half-budget checks with a prespecified two-part estimator.

Training labels come from inner out-of-fold replay. Each model estimates the
probability of a strict loss and two conditional mean magnitudes. Their signed
expectation and a fixed equal-weight blend with the corresponding frozen mean
are the only scores. No candidate tuning or budget-specific fitting is used.
"""
import torch
import gates as G


def _probability(f, h, w, negative):
    # Logistic penalty is the existing ridge penalty scaled by the maximum
    # Bernoulli curvature, 1/4. Center the weak intercept prior at prevalence.
    prevalence = w @ negative
    prior = f.new_zeros(f.shape[1])
    prior[0] = torch.logit(prevalence, eps=1e-10)
    ridge = f.new_full((f.shape[1],), 0.5)
    ridge[0] = 0.025
    beta = prior.clone()
    for _ in range(16):
        p = (f @ beta).sigmoid()
        gradient = f.T @ (w * (p - negative)) + ridge * (beta - prior)
        curvature = (f.T * (w * p * (1 - p))) @ f + ridge.diag()
        beta -= torch.linalg.solve(curvature, gradient).clamp(-1, 1)
    pred = (h @ beta).sigmoid()
    # For single-class training folds, retain the exact empirical probability.
    return torch.where((prevalence <= 1e-12) | (prevalence >= 1 - 1e-12),
                       prevalence.round(), pred)


def _magnitude(f, h, mass, magnitude):
    # Conditional ridge with an unpenalized subgroup mean. Empty strata
    # contribute zero, including in training blocks without negative gains.
    w = mass / mass.sum().clamp_min(1e-12)
    center = w @ f
    baseline = w @ magnitude
    a = f - center
    gram = (a.T * w) @ a
    ridge = torch.eye(f.shape[1], device=f.device, dtype=f.dtype) * 2.0
    slope = torch.linalg.solve(gram + ridge, a.T @ (w * (magnitude - baseline)))
    return (baseline + (h - center) @ slope).clamp_min(0)


def _arm(x, z, w, simulation):
    keys = G.BASE + G.SIM if simulation else G.BASE
    train = {k: x[k].double() for k in keys + ['delta']}
    test = {k: z[k].double() for k in keys}
    if simulation:
        train['A'] = x['A'].double()
    def matrix(data):
        return torch.stack([data[k] for k in keys], 1)

    F, H = G.scaled(w[None], matrix(train), matrix(test))
    f, h = F[0], H[0]
    d = train['delta']
    negative = (d < 0).double()
    p = _probability(f, h, w, negative)
    gain = _magnitude(f[:, 1:], h[:, 1:], w * (1 - negative), d.abs())
    loss = _magnitude(f[:, 1:], h[:, 1:], w * negative, d.abs())
    signed = (1 - p) * gain - p * loss
    mu, _ = G.fit(train, test, w[None], 'full' if simulation else 'no_sim')
    return signed, 0.5 * (signed + mu[0]), p


@torch.no_grad()
def predict(x, z):
    """Return four signed scores and two negative probabilities by window."""
    forbidden = set('delta A y panel read blind subfold group patient ell lag prop end freshness bridge6 mt mtf'.split())
    if forbidden.intersection(z):
        raise ValueError('Invalid held-out features')
    w = x['wt'].double()
    if not (w.ndim == 1 and w.isfinite().all() and (w >= 0).all() and w.sum() > 0):
        raise ValueError('Invalid training weights')
    w = w / w.sum()
    scores, probs = {}, {}
    for simulation, suffix in ((True, ''), (False, '_no_sim')):
        d, blend, p = _arm(x, z, w, simulation)
        scores['hurdle' + suffix] = d
        scores['blend' + suffix] = blend
        probs['hurdle' + suffix] = p
    values = torch.stack([*scores.values(), *probs.values()])
    assert values.shape == (6, len(z[G.BASE[0]]))
    assert values.dtype == torch.float64 and values.isfinite().all()
    assert ((values[-2:] >= 0) & (values[-2:] <= 1)).all()
    return scores, probs
