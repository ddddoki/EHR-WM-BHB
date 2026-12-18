"""Inference-time mechanism ablations on the frozen, blind BHB reader.

Replay only after rankings are locked. Scores use the same observed panel,
target, member-specific prior quantile bridge and split quadrature as
joint.full_replay. An ablation does not refit any weights. Hybrids are
diagnostic forecast distributions, not refitted generative models.

The four switches are independent. Posterior state weights and member
evidence always come from the *original* observation model. The prior state
scale t includes panel-related variation. The conditional state scale s
removes that variation even if the conditional mean shift is turned off.
Member probabilities are equal before panel evidence and proportional to the
panel likelihood after disclosure. The member-specific thresholds always
come from the original prior, even when a switch is disabled.
"""
import torch
import joint as J


# Posterior state weights, residual mean shift, conditional scale, member evidence.
SWITCHES = {
    "full":               (True,  True,  True,  True),
    "no_state_reweight":  (False, True,  True,  True),
    "no_mean_shift":      (True,  False, True,  True),
    "no_state_or_shift":  (False, False, True,  True),
    "no_scale_update":    (True,  True,  False, True),
    "no_member_reweight": (True,  True,  True,  False),
    "reweight_only":      (True,  False, False, True),
    "state_only":         (True,  False, False, False),
    "all_off":            (False, False, False, False),
}


def _scores(law, gs, panel, y):
    """Compute a CRPS vector per control at the original n=160 resolution."""
    x, quadrature = J.qgrid(y, 160)
    p = J.cdf(law, x.log()).clamp(1e-14, 1 - 1e-14)
    z = (x >= y[:, None]).double()
    bounds = [J.invcdf(J.marginal(g), p) for g in gs]
    r = panel[:, None]
    reference, member = J.conditional(gs, r, bounds)
    reference = reference[:, 0]
    member = member[:, 0]
    assert member.shape == (len(y), len(gs))
    uniform = torch.full_like(member, 1. / len(gs))
    components = []
    for g, cut in zip(gs, bounds):
        w, m, s, _, _ = J.posterior(g, r)
        components.append((cut, (g["w"], w[:, 0]), (g["m"], m[:, 0]), (g["t"], s)))

    def crps(q):
        return ((q - z).square() * quadrature).sum(1)

    result = {"hidden": crps(p)}
    for label, (state, shift, scale, evidence) in SWITCHES.items():
        alpha = member if evidence else uniform
        pooled = torch.zeros_like(p)
        for j, (cut, weights, means, scales) in enumerate(components):
            wk, mk, sk = weights[int(state)], means[int(shift)], scales[int(scale)]
            field = torch.special.ndtr((cut[:, :, None] - mk[:, None]) / sk[:, None])
            native = (field * wk[:, None]).sum(-1)
            pooled += alpha[:, j, None] * native
        assert pooled.isfinite().all() and pooled.amin() >= 0 and pooled.amax() <= 1 + 1e-9
        if label == "full":
            torch.testing.assert_close(pooled, reference, rtol=0, atol=1e-11)
            pooled = reference
        elif label == "all_off":
            # Do not shortcut this reconstruction. The finite bisection of
            # member inverse CDFs creates a small numerical integration error.
            torch.testing.assert_close(pooled, p, rtol=0, atol=1e-8)
        result[label] = crps(pooled)
    torch.testing.assert_close(result["all_off"], result["hidden"], rtol=1e-8, atol=1e-8)
    assert all(v.shape == y.shape and v.isfinite().all() and v.dtype == torch.float64
               and (v >= 0).all() for v in result.values())
    return result


@torch.no_grad()
def evaluate_reader(t, target):
    """Match joint.full_replay(t, target), extending it with mechanism controls."""
    from large import _load, FULL
    assert t["blind_target"] and not t["x"]["ell"].count_nonzero()
    assert "blind" not in t and "read" not in t
    tasks, order, _, _ = _load(FULL)
    ix = t["ix"]
    panel = (J.td(tasks["B"]["panel"][order[ix]]) - t["mu"]) / t["sd"]
    return _scores(t["law"], t["gs"], panel, J.td(target["y"][ix]))
