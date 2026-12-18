"""Simulated pre-read CRPS gain distributions for the blind BHB reader.

Run in this directory with CUDA_VISIBLE_DEVICES=GPU "$PY" -u scenario.py.
Inputs are the 25 trusted private blind reader caches. Only the fitted laws
enter the simulation. Keep sim_PRIVATE on the same private host.
"""
import os
import sys
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BLIND = HERE.parent / "veriworld_p0_20261218_v2" / "blind"
sys.path.insert(0, str(BLIND))

import numpy as np
import torch
import joint as j
from direction import _grid

SAMPLES, SEED = 512, 5839
FEATURES = ("sv", "sup", "sdown", "ssd", "spos", "sq10", "sq50", "sq90", "shi", "slo",
            "sasd", "srise", "sfall", "sright", "sleft", "sdis", "sms", "smin", "smax")


def conditional(gs, panels, bounds):
    """Return the pooled CDF, member CDFs and posterior-weighted disagreement."""
    fields, logits = [], []
    for g, cut in zip(gs, bounds, strict=True):
        w, m, s, logp, _ = j.posterior(g, panels)
        f = torch.special.ndtr((cut[:, None, :, None] - m[:, :, None]) / s[:, None, None])
        fields.append((f * w[:, :, None]).sum(-1))
        logits.append(logp)
    log = torch.stack(logits, -1)
    prob = (log - log.logsumexp(-1, keepdim=True)).exp()
    post = sum(c * prob[:, :, k, None] for k, c in enumerate(fields))
    var = sum((c - post).square() * prob[:, :, k, None] for k, c in enumerate(fields))
    return post, fields, var


def gain_bins(p, q, dw):
    """Integrate out the simulated outcome given its panel on the V grid.

    At the n ordered thresholds there are n+1 possible indicator vectors Z.
    Bin b has zeros before b and ones thereafter. Its probability is a CDF
    difference and its gain is sum_i (q_i-p_i) w_i (2 Z_i - p_i - q_i).
    Conditional mean gain is exactly the squared displacement on this grid.
    """
    zero = torch.zeros_like(q[..., :1])
    prob = torch.diff(q, prepend=zero, append=torch.ones_like(zero))
    # Saturated normal CDFs can yield roundoff just outside [0, 1].
    assert prob.amin() >= -1e-10
    prob.clamp_min_(0)
    prob /= prob.sum(-1, keepdim=True)
    suffix = dw.flip(-1).cumsum(-1).flip(-1)
    gain = 2 * torch.cat((suffix, zero), -1) - ((q + p) * dw).sum(-1, keepdim=True)
    return gain, prob


def tails(gain, mass):
    """Weighted left quantiles and signed tail means with fractional cutoff atoms."""
    val, idx = gain.sort(dim=1, stable=True)
    weight = mass.gather(1, idx)
    cdf = weight.cumsum(1)
    level = gain.new_tensor([.1, .5, .9]).expand(len(val), -1).contiguous()
    k = torch.searchsorted(cdf, level).clamp_max(val.shape[1] - 1)
    q10, q50, q90 = val.gather(1, k).unbind(1)
    lo = q10 - 10 * ((q10[:, None] - val).clamp_min(0) * weight).sum(1)
    hi = q90 + 10 * ((val - q90[:, None]).clamp_min(0) * weight).sum(1)
    return dict(sq10=q10, sq50=q50, sq90=q90, slo=lo, shi=hi)


@torch.no_grad()
def simulate(law, gs, uniform):
    p, bounds, wt = _grid(law, gs)
    prior = p[:, None]
    gains, masses, displacements, members, paired = [], [], [], [], []
    rise, right, disagreement = (torch.zeros_like(p[:, 0]) for _ in range(3))
    n = len(gs) * len(uniform)
    for k, g in enumerate(gs):
        reports, native_y = j.draw_panel(g, uniform)
        member = torch.zeros_like(rise)
        for r, y in zip(reports.split(128, 1), native_y.split(128, 1), strict=True):
            q, fields, var = conditional(gs, r, bounds)
            d = q - prior
            dw = d * wt
            a = d.square() @ wt
            displacements.append(a)
            # The quantile bridge maps native outcomes by rank. Comparing to
            # the member-specific inverse quantiles applies it without fitting.
            z = (y[:, :, None] <= bounds[k][:, None]).to(p.dtype)
            paired.append(((2 * z - prior - q) * dw).sum(-1))
            gain, prob = gain_bins(prior, q, dw)
            gains.append(gain.flatten(1))
            masses.append(prob.flatten(1))
            # Same pooled reader, with member k generating both R and Y.
            member += (((2 * fields[k] - prior - q) * dw).sum(-1)).sum(1)
            rise += (d.clamp_max(0).square() @ wt).sum(1)
            right += (((d * dw) * (prior >= .5)).sum(-1)).sum(1)
            disagreement += (var @ wt).sum(1)
        members.append(member / len(uniform))

    a = torch.cat(displacements, 1)
    v = a.mean(1)
    g = torch.cat(gains, 1)
    mass = torch.cat(masses, 1) / n
    del gains, masses
    member = torch.stack(members, 1)
    result = dict(
        sv=v, sup=(mass * g.clamp_min(0)).sum(1), sdown=(mass * (-g).clamp_min(0)).sum(1),
        ssd=(mass * (g - v[:, None]).square()).sum(1).sqrt(), spos=(mass * (g > 0)).sum(1),
        sasd=a.std(1, unbiased=False), srise=rise / n, sfall=(v - rise / n).clamp_min(0),
        sright=right / n, sleft=(v - right / n).clamp_min(0), sdis=disagreement / n,
        sms=member.std(1, unbiased=False), smin=member.amin(1), smax=member.amax(1),
        **tails(g, mass))
    # Paired Monte Carlo outcomes are a diagnostic only. No sample paths leave here.
    direct = torch.cat(paired, 1).mean(1)
    return result, direct


def check(x, reference):
    assert set(x) == set(FEATURES)
    matrix = torch.stack([x[key] for key in FEATURES])
    assert matrix.dtype == torch.float64 and matrix.shape == (len(FEATURES), len(reference))
    assert torch.isfinite(matrix).all()
    v = x["sv"]
    assert torch.allclose(v, reference, rtol=2e-7, atol=2e-10)
    for estimate in (x["sup"] - x["sdown"], x["srise"] + x["sfall"], x["sright"] + x["sleft"]):
        assert torch.allclose(estimate, v, rtol=2e-8, atol=2e-10)
    assert ((x["spos"] >= 0) & (x["spos"] <= 1 + 1e-12)).all()
    assert (x["smin"] <= x["smax"]).all()
    quantiles = torch.stack([x[k] for k in ("slo", "sq10", "sq50", "sq90", "shi")])
    assert (quantiles.diff(dim=0) >= -1e-10).all()


def source(name):
    pack = j.read(BLIND / "large_PRIVATE" / f"{name}_PRIVATE.pt")
    assert pack.get("blind_target") is True and not pack["x"]["ell"].count_nonzero()
    # Discard everything except the model, V reference and split metadata.
    return pack["law"], pack["gs"], pack["x"]["V"], pack["ix"], pack["tr"]


def main():
    os.umask(0o077)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.08)
    torch.set_num_threads(1)
    dest = HERE / "sim_PRIVATE"
    dest.mkdir(mode=0o700, exist_ok=True)
    start = time.monotonic()
    u = j.uniform(SAMPLES, 5, SEED)
    assert torch.equal(u, j.uniform(SAMPLES, 5, SEED))
    folds = {i: source(f"o{i}")[3] for i in range(5)}
    assert np.array_equal(np.sort(np.concatenate(list(folds.values()))), np.arange(194))
    pairs = [(i, i) for i in folds] + [(i, k) for i in folds for k in folds if i != k]
    audit = []
    for step, (outer, held) in enumerate(pairs, 1):
        name = f"o{held}" if outer == held else f"i{outer}_{held}"
        law, gs, reference, ix, tr = source(name)
        assert len(gs) == 3 and np.array_equal(ix, folds[held])
        expected = np.concatenate([rows for i, rows in folds.items() if i not in (outer, held)])
        assert np.array_equal(tr, np.sort(expected))
        extra, paired = simulate(law, gs, u)
        check(extra, reference)
        assert paired.is_cuda and torch.isfinite(paired).all() and all(x.is_cuda for x in extra.values())
        if step == 1:
            again, audit_pair = simulate(law, gs, u)
            assert torch.equal(audit_pair, paired) and all(torch.equal(again[k], v) for k, v in extra.items())
        v = extra["sv"]
        audit.append(torch.stack((v, paired, (v-reference).abs(),
                                  (v-extra["sup"]+extra["sdown"]).abs()), 1))
        j.save(dest / f"{name}.pt", dict(blind_target=True, ix=ix, tr=tr, extra=extra))
        if step % 5 == 0:
            j.log("scenario_progress", packs=step, elapsed_s=round(time.monotonic()-start, 2),
                  peak_MiB=torch.cuda.max_memory_allocated() // 2**20)
    v, paired, v_error, identity_error = torch.cat(audit).unbind(1)
    j.log("scenario_done", packs=len(pairs), features=len(FEATURES), samples_per_member=SAMPLES,
          seed=SEED, repeated_exact=True, mean_v=float(v.mean()), mean_paired_gain=float(paired.mean()),
          paired_rmse=float((paired-v).square().mean().sqrt()), max_v_error=float(v_error.max()),
          max_identity_error=float(identity_error.max()))


if __name__ == "__main__":
    main()
