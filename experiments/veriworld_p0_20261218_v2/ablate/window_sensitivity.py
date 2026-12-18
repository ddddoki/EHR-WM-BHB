"""Recompute quotas with one vote per window using already locked selector scores."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

import run_ablation as main
from selector_ablation import ABLATIONS, BUDGETS, controls, fit, frac, grouped, merge


METRICS = ("patient_gain", "patient_mass", "patient_gain_at_mass", "patient_crps",
           "window_gain", "window_mass", "window_gain_at_mass", "window_crps")
QUOTAS = ("patient", "window")


def recover(a, src, work, j, blind, lock):
    """Deterministic reconstruction. No new tuning, no bootstrap refits."""
    blocks = [main.read_block(a, src, work, j, k, blind) for k in range(5)]
    assert lock["fold"] == j and lock["cache_hashes"] == [list(h) for _, h in blocks]
    x = merge([v for k, (v, _) in enumerate(blocks) if j != k])
    z = blocks[j][0]
    state = dict(models={key: fit(x, z, key, blind) for key in ABLATIONS},
                 simple=controls(x, z, blind), fixed=main.td(lock["fixed"]))
    assert main.sealed_digest(**state) == lock["scores_sha256"]
    return state


def window_weights(W):
    """Each sampled patient contributes every window once per sampled copy."""
    assert (W[0] > 0).all()
    ratio = W/W[0]
    count = ratio.round()
    torch.testing.assert_close(count, ratio, atol=1.e-10, rtol=0.)
    assert (count[0] == 1).all()
    total = count.sum(1)
    assert total.min() > 0
    return count/total[:, None], total


def evaluate(state, W, U, hidden, shown):
    """Evaluate both decisions with both estimands on exactly the same draws."""
    b = W.new_tensor(BUDGETS)/100
    d = hidden-shown
    errors, result = [], {}
    for quota, decision in zip(QUOTAS, (W, U)):
        for policy, scores in main.rankings(state, decision):
            assert scores.isfinite().all()
            actions = torch.stack([frac(grouped(scores[:, i].expand_as(decision), decision), h/100)
                                   for i, h in enumerate(BUDGETS)], 1)
            err = (decision[:, None]*actions).sum(-1)-b
            errors.append(float(err.abs().max()))
            columns = []
            for weights in (W, U):
                mass = (weights[:, None]*actions).sum(-1)
                gain = (weights[:, None]*(actions-b[None, :, None])) @ d
                matched = (weights[:, None]*(actions-mass[:, :, None])) @ d
                actual = (weights[:, None]*((1-actions)*hidden+actions*shown)).sum(-1)
                expected = (weights @ hidden)[:, None]-mass*(weights @ d)[:, None]
                torch.testing.assert_close(expected-actual, matched, atol=1.e-10, rtol=0.)
                columns.extend((gain, mass, matched, actual))
            result[quota, policy] = torch.stack(columns, 2).cpu().numpy()
    assert max(errors) < 1.e-9
    return result, max(errors)


def accumulate(aggregate, mode, fold, n, copies):
    # Pool patient summaries by patients. Pool window summaries by each sample's
    # actual window count, which can change when patients have different lengths.
    for (quota, policy), v in fold.items():
        key = mode, quota, policy
        if key not in aggregate:
            aggregate[key] = np.zeros_like(v)
        aggregate[key][:, :, :4] += v[:, :, :4]*n
        aggregate[key][:, :, 4:] += v[:, :, 4:]*copies[:, None, None]


def normalize(aggregate, patients, windows):
    assert patients == 132 and windows[0] == 194
    for key, a in aggregate.items():
        a[:, :, :4] /= patients
        a[:, :, 4:] /= windows[:, None, None]
        aggregate[key] = np.concatenate((a, a.mean(1, keepdims=True)), 1)


def rows(values):
    for j, h in enumerate(main.POINTS):
        yield [h, *[v for k in range(len(METRICS)) for v in main.ci(values[:, j, k])]]


def report(aggregate, out, ref):
    records, pairs = [], []
    for key, values in aggregate.items():
        mode, quota, policy = key
        records.extend([[*key, *r] for r in rows(values)])
        contrasts = []
        if quota == "window":
            contrasts.append(("quota", key, (mode, "patient", policy)))
            if policy != "full":
                contrasts.append(("policy", (mode, quota, "full"), key))
            if mode == "blind":
                contrasts.append(("mode", key, ("known", quota, policy)))
        for kind, left, right in contrasts:
            diff = aggregate[left]-aggregate[right]
            pairs.extend([[kind, *left, *right, *r] for r in rows(diff)])

    # The patient-quota arm must reproduce the original paired analysis.
    checks = []
    with (ref/"gains.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = r["mode"], "patient", r["policy"]
            i = list(map(str, main.POINTS)).index(r["budget"])
            for index, names in [(0, ("gain", "low", "high")), (3, ("crps", "crps_low", "crps_high"))]:
                observed = main.ci(aggregate[k][:, i, index])
                checks.extend(abs(v-float(r[field])) for v, field in zip(observed, names))
    assert len(checks) == len(records)//2*6 and max(checks) < 1.e-9
    cols = "budget "+" ".join(m+s for m in METRICS for s in ("", "_low", "_high"))
    main.write_csv(out/"summary.csv", "mode quota policy "+cols, records)
    main.write_csv(out/"contrasts.csv", "kind left_mode left_quota left_policy "
                   "right_mode right_quota right_policy "+cols, pairs)
    return dict(rows=len(records), pairs=len(pairs), reproduced_values=len(checks), max_ref_error=max(checks))


@torch.no_grad()
def run(args):
    if not __debug__:
        raise RuntimeError("Protocol checks require assertions")
    os.umask(0o077)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.05)
    torch.set_float32_matmul_precision("highest")
    base, blind = args.archive.resolve(), args.blind.resolve()
    ref = args.reference.resolve() if args.reference else main.HERE/args.mode
    out = args.out.resolve() if args.out else main.HERE/("window_"+args.mode)
    out.mkdir(parents=True, exist_ok=True)
    verify = json.loads((ref/"verify.json").read_bytes())
    assert main.digest(ref/"locks.json") == verify["locks_sha256"]
    assert main.digest(ref/"gains.csv") == verify["hashes"]["gains.csv"]
    locks = json.loads((ref/"locks.json").read_bytes())
    for name, h in locks["scripts"].items():
        assert main.digest(main.HERE/name) == h

    a = main.cohort(base)
    sources = {"known": (base/main.KNOWN/"large_PRIVATE", base/main.UPGRADE/"work_PRIVATE")}
    if args.mode == "both":
        sources["blind"] = (blind/"large_PRIVATE", blind/"work_PRIVATE")
    assert list(sources) == verify["modes"] and list(BUDGETS) == locks["budgets"]
    states = {}
    for mode, (src, work) in sources.items():
        with np.load(base/main.INPUT, allow_pickle=False) as raw:
            q = raw["q"] if mode == "known" else raw["q"][:, 1:].copy()
        state = [recover(dict(a, query=q), src, work, j, mode == "blind", locks["folds"][mode][j])
                 for j in range(5)]
        states[mode] = state
        print("restored", mode, len(state), flush=True)

    # Evaluate only once all scores have passed exact digest checks.
    os.environ["VW_BASE"] = str(base)
    modules = blind if (blind/"joint.py").is_file() else base/main.KNOWN
    sys.path[:0] = [str(modules), str(base/"veriworld_20261216_r2")]
    from joint import full_replay
    assert main.digest(base/main.KNOWN/"full_PRIVATE.npz") == "ebae682279c85e18e2f9ec383b85472b8918c5ffef378e1abf4967b482bd1b93"
    with np.load(base/main.INPUT, allow_pickle=False) as raw:
        target = dict(y=raw["y"])
    aggregate = {}
    patients, maxerr = 0, 0.
    windows = np.zeros(main.NBOOT+1)
    for j in range(5):
        n, W = main.samples(a, j)
        U, copies = window_weights(W)
        patients += n
        windows += copies.cpu().numpy()
        for mode, (src, _) in sources.items():
            file = src/f"o{j}_PRIVATE.pt"
            assert main.digest(file) == locks["folds"][mode][j]["cache_hashes"][j][0]
            t = torch.load(file, weights_only=False, map_location="cuda")
            hidden, shown = full_replay(t, target)
            fold, error = evaluate(states[mode][j], W, U, hidden, shown)
            maxerr = max(maxerr, error)
            accumulate(aggregate, mode, fold, n, copies.cpu().numpy())
        print("scored", j, flush=True)
    normalize(aggregate, patients, windows)
    checks = report(aggregate, out, ref)
    checks.update(modes=list(sources), patients=patients, windows=int(windows[0]),
                  locked_sha256=verify["locks_sha256"], resamples=main.NBOOT, max_quota_error=maxerr,
                  script_sha256=main.digest(Path(__file__)),
                  hashes={f: main.digest(out/f) for f in ("summary.csv", "contrasts.csv")})
    main.write_json(out/"verify.json", checks)
    print("verified", json.dumps(checks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("known", "both"), required=True)
    parser.add_argument("--archive", type=Path, default=main.HERE.parent.parent)
    parser.add_argument("--blind", type=Path, default=main.HERE.parent/"blind")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
