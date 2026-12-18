"""Aggregate 50% budget diagnostics for two locked, unscaled CRPS scores.

The first row of W contains point weights. The other rows are patient bootstrap
weights. Weights sum to one within each fold and replicate. At 50% the scores
supplied here must be the signed gain estimates (not percentile ranks).

The main-only allocation is max(a_main - a_control, 0) and the control-only
allocation is its reverse. Both include fractional decisions. The scopes
main_only and control_only mean switched mass, not disjoint patient groups.
A boundary band spans the top 40% through 60% of the weighted score ordering.
For partially included tied reports, both policies use the same within-report
fraction coordinate. Each band's overlap is computed on that coordinate.

Contributions use total patient weight. Rates and conditional means pool
numerators and denominators across folds before dividing. Empty denominators
are undefined. Percentile limits use only the defined paired replicates, and
valid_bootstrap records their count. No labels enter allocations or bands.
"""
import csv
from pathlib import Path

import numpy as np
import torch


def _allocation(w, score):
    score = score[2] if score.ndim == 2 and score.size(0) == 4 else score
    assert score.shape == (w.size(1),)
    # Match the existing replay's 1e-12 ties. Compute all weighted ranks
    # independently of the training process and replay implementation.
    q = (score * 1e12).round().long()
    higher = w @ (q[:, None] > q[None, :]).double()
    tied = w @ (q[:, None] == q[None, :]).double()
    def at(b):
        return ((b - higher) / tied.clamp_min(1e-20)).clamp(0, 1)
    a = at(.5)
    assert ((w * a).sum(1) - .5).abs().max() < 1e-10
    # Midpoint cutoff for a strict split, exact tied score otherwise.
    chosen = torch.where((w > 0) & (a > 1e-10), score, torch.inf)
    skipped = torch.where((w > 0) & (a < 1 - 1e-10), score, -torch.inf)
    threshold = .5 * (chosen.amin(1, True) + skipped.amax(1, True))
    return score, at(.4), a, at(.6), (score - threshold).abs()


@torch.no_grad()
def fold_stats(W, main, no_sim, delta):
    """Return CPU arrays of replicate-level sums only, no window-level outputs."""
    assert W.ndim == 2 and delta.shape == (W.size(1),)
    assert all(v.isfinite().all() and v.dtype == torch.float64 and
               v.device == W.device for v in (W, main, no_sim, delta))
    assert (W >= 0).all() and (W.sum(1) - 1).abs().max() < 1e-10
    sm, m40, m, m60, distance_m = _allocation(W, main)
    sh, h40, h, h60, distance_h = _allocation(W, no_sim)
    into, out = (m - h).relu(), (h - m).relu()
    # Each direction has an interval with a higher action and a lower one.
    # Overlap with the upper and lower sides of the two quotas is exact.
    both = ((torch.minimum(m, h60) - torch.maximum(h, m40)).relu() +
            (torch.minimum(h, m60) - torch.maximum(m, h40)).relu())
    near_m = (m - torch.maximum(h, m40)).relu() + (torch.minimum(h, m60) - m).relu()
    near_h = (h - torch.maximum(m, h40)).relu() + (torch.minimum(m, h60) - h).relu()
    assert (both - torch.minimum(near_m, near_h)).amax() < 1e-10
    assert (near_m + near_h - both - into - out).amax() < 1e-10
    feats = torch.stack((torch.ones_like(delta), (delta < 0).double(),
                         (-delta).relu(), delta.relu(), delta, sm, sh), 1)
    rows = {}
    for key, a in [('main_selected', m), ('control_selected', h),
                   ('both_selected', torch.minimum(m, h)), ('main_only', into),
                   ('control_only', out), ('both_skipped', 1 - torch.maximum(m, h))]:
        wa = W * a
        rows[key] = wa @ feats
        if key in ('main_only', 'control_only'):
            active = (a > 0).double()
            rows[key + '_band'] = torch.stack((
                wa.sum(1), (wa * distance_m).sum(1), (wa * distance_h).sum(1),
                (W * active * near_m).sum(1), (W * active * near_h).sum(1),
                (W * active * both).sum(1)), 1)
    diff = rows['main_only'] - rows['control_only']
    assert diff[:, 0].abs().max() < 1e-10
    torch.testing.assert_close(diff, rows['main_selected'] - rows['control_selected'],
                               rtol=0, atol=1e-10)
    return {k: a.cpu().numpy() for k, a in rows.items()}


def _ratio(v, mass):
    return np.divide(v, mass, out=np.full_like(v, np.nan), where=mass > 1e-10)


def _switches(row):
    mass, harmed, loss, benefit, gain, pred_m, pred_h = row.T
    return dict(mass=mass, negative_rate=_ratio(harmed, mass),
                severity_given_negative=_ratio(loss, harmed),
                loss_per_mass=_ratio(loss, mass), benefit_per_mass=_ratio(benefit, mass),
                gain_per_mass=_ratio(gain, mass), mean_main_score=_ratio(pred_m, mass),
                mean_control_score=_ratio(pred_h, mass), loss_contribution=loss,
                benefit_contribution=benefit, gain_contribution=gain)


def _band(row):
    mass, dm, dh, near_m, near_h, both = row.T
    return dict(mass=mass, mean_distance_main_cutoff=_ratio(dm, mass),
                mean_distance_control_cutoff=_ratio(dh, mass),
                share_near_main=_ratio(near_m, mass), share_near_control=_ratio(near_h, mass),
                share_near_both=_ratio(both, mass),
                share_near_either=_ratio(near_m + near_h - both, mass))


def _write(path, scopes):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scope', 'metric', 'estimate', 'low', 'high', 'valid_bootstrap'])
        for scope, metrics in scopes.items():
            for metric, v in metrics.items():
                y = v[1:][np.isfinite(v[1:])]
                has_point = np.isfinite(v[0])
                ci = np.quantile(y, [.025, .975]) if has_point and len(y) else ['', '']
                writer.writerow([scope, metric, v[0] if has_point else '', *ci, len(y)])


def summarize(folds, out_dir):
    """Pool (patient count, fold_stats) pairs and write only aggregate tables."""
    n = sum(k for k, _ in folds)
    assert n > 0 and all(k > 0 for k, _ in folds)
    pooled = {key: sum(k * values[key] for k, values in folds) / n for key in folds[0][1]}
    switches = {k: _switches(a) for k, a in pooled.items() if not k.endswith('_band')}
    for label, left, right in [('switched_difference', 'main_only', 'control_only'),
                               ('selected_difference', 'main_selected', 'control_selected')]:
        switches[label] = {k: v - switches[right][k] for k, v in switches[left].items()}
    d = switches['switched_difference']
    np.testing.assert_allclose(d['gain_contribution'], d['benefit_contribution'] -
                               d['loss_contribution'], rtol=0, atol=1e-10)
    np.testing.assert_allclose(d['gain_contribution'],
                               switches['selected_difference']['gain_contribution'],
                               rtol=0, atol=1e-10)
    bands = {k: _band(pooled[k + '_band']) for k in ('main_only', 'control_only')}
    bands['all_switched'] = _band(pooled['main_only_band'] + pooled['control_only_band'])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / 'half_switches.csv', switches)
    _write(out_dir / 'half_boundary.csv', bands)
