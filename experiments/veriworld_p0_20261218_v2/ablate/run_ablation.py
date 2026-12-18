"""Locked patient-paired BHB selector ablations. Exports aggregates only."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

from selector_ablation import ABLATIONS, BUDGETS, controls, extract, fit, frac, grouped, merge, tune_fixed


HERE = Path(__file__).resolve().parent
KNOWN = "veriworld_nested_bhb_20261218_v1"
UPGRADE = "veriworld_nested_upgrade_20261218_v1"
MECHANISM = "veriworld_budget_mechanism_20261218_v1"
INPUT = "veriworld_wm_20261217_v1/input_PRIVATE.npz"
EXPERTS = ("small", "broad", "mtgp", "calibrated")
POINTS = (*BUDGETS, "mean")
NBOOT = 4000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def write_csv(path, head, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head.split())
        w.writerows(rows)


def td(x):
    return torch.as_tensor(x, dtype=torch.double, device="cuda")


def cohort(base):
    assert digest(base/INPUT) == "c0d40a89a7f30fa0055352d206d6d30e2b8789e9a5a6bc28cb4eb2126c7ab091"
    den = base/KNOWN/"density_PRIVATE.npy"
    assert digest(den) == "780063777bbf9cf862d264dba5b2c26d49f9b6968c3b98d60b3bc4aedec1c279"
    with np.load(base/INPUT, allow_pickle=False) as f:
        a = {k: f[k] for k in ("fold", "pid", "draw", "ev", "w")}
    a["density"] = np.load(den, allow_pickle=False)
    assert len(a["fold"]) == 194 and len(set(a["pid"])) == 132 and len(set(a["draw"])) == 135
    assert np.allclose(np.bincount(a["pid"], weights=a["w"]), 1.)
    assert np.array_equal(a["fold"], (np.random.default_rng(20261217).permutation(132)%5)[a["pid"]])
    return a


def read_block(a, src, work, j, k, blind):
    inner = j != k
    stem = f"i{j}_{k}" if inner else f"o{j}"
    files = [src/(stem+"_PRIVATE.pt"), work/(stem+".pt")]
    t, u = [torch.load(path, weights_only=False, map_location="cuda") for path in files]
    ix = np.flatnonzero(a["fold"] == k)
    tr = np.flatnonzero(~np.isin(a["fold"], (j, k)))
    for pack in (t, u):
        assert pack.get("blind_target", False) is blind
        assert np.array_equal(pack["ix"], ix) and np.array_equal(pack["tr"], tr)
    for key in ("pid", "draw"):
        assert set(a[key][tr]).isdisjoint(a[key][np.isin(a["fold"], (j, k))])
    assert ("blind" in t) == ("read" in t) == inner
    assert set(t["x"]) == set("V MI iqr med u risk entropy density ell ta".split())
    assert set(u["extra"]) == ({"mt", "dis", "A"} if inner else {"mt", "dis"})
    q = td(a["query"][ix])
    assert torch.equal(t["x"]["ta"], q[:, -1]*12.)
    assert torch.equal(t["x"]["density"], td(a["density"][ix]))
    if blind:
        assert q.shape[1] == 2 and not t["x"]["ell"].count_nonzero()
    else:
        assert q.shape[1] == 3 and torch.equal(t["x"]["ell"], q[:, 0]*12.-q[:, 2]*12.)
    z = extract(t, u["extra"], td(a["ev"][ix]), q, td(a["w"][ix]), blind)
    if inner:
        z["delta"] = t["blind"]-t["read"]
        assert z["delta"].isfinite().all()
    return z, tuple(digest(p) for p in files)


def sealed_digest(models, simple, fixed):
    h = hashlib.sha256()
    for name, model in models.items():
        h.update(str((name, model.small, model.broad, model.gp)).encode())
        for v in (model.values, model.gate):
            h.update(v.detach().cpu().numpy().tobytes())
    for name, v in simple.items():
        h.update(name.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    h.update(fixed.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def lock_fold(a, src, work, j, blind):
    blocks = [read_block(a, src, work, j, k, blind) for k in range(5)]
    train = [z for k, (z, _) in enumerate(blocks) if k != j]
    z, sha = blocks[j]
    x = merge(train)
    assert abs(float(x["wt"].sum()+z["wt"].sum())-132.) < 1.e-8
    models = {key: fit(x, z, key, blind) for key in ABLATIONS}
    simple = controls(x, z, blind)
    fixed, utility, ties = tune_fixed(train, blind)
    state = dict(models=models, simple=simple, fixed=fixed)
    entry = dict(fold=j, cache_hashes=[v for _, v in blocks], scores_sha256=sealed_digest(**state),
                 fixed=fixed.tolist(), fixed_inner_mean=utility, candidates=1771, tied=ties,
                 weights={k: m.gate.tolist() for k, m in models.items()})
    return state, entry


def samples(a, j):
    """Identical CUDA RNG and batch sizes to nested_bhb/assess.boot."""
    ix = np.flatnonzero(a["fold"] == j)
    ids, p = np.unique(a["pid"][ix], return_inverse=True)
    n = len(ids)
    wt = td(a["w"][ix]/n)
    p = torch.as_tensor(p, device="cuda", dtype=torch.long)
    torch.manual_seed(20261216+j+1)
    blocks = []
    for start in range(0, NBOOT+1, 256):
        m = min(256, NBOOT+1-start)
        samp = torch.randint(n, (m, n), device="cuda")
        count = td(torch.zeros_like(samp)).scatter_add_(1, samp, td(torch.ones_like(samp)))
        if start == 0:
            count[0] = 1
        blocks.append(count[:, p]*wt)
    W = torch.cat(blocks)
    assert (W.sum(1)-1).abs().max() < 1.e-10 and torch.equal(wt, W[0])
    return n, W


def rankings(state, W):
    for name, model in state["models"].items():
        X = model.ranked(W)
        yield name, model.gate @ X
        if name == "full":
            yield "best_fixed", state["fixed"][None].expand(4, -1) @ X
            for k, label in enumerate(EXPERTS):
                yield label, X[:, k:k+1].expand(-1, 4, -1)
    for name, vec in state["simple"].items():
        yield name, vec[None, None].expand(1, 4, -1)


def replay(state, W, hidden, shown, V):
    b = W.new_tensor(BUDGETS)/100
    delta = hidden-shown
    reader = dict(hidden=W@hidden, read=W@shown, delta=W@delta, anticipated=W@V,
                  underestimation=W@(delta-V))
    random = reader["hidden"][:, None]-b*reader["delta"][:, None]
    gains, crps = {}, {}
    maxerr = 0.
    for name, scores in rankings(state, W):
        assert scores.isfinite().all()
        actions = torch.stack([frac(grouped(scores[:, i].expand_as(W), W), h/100)
                               for i, h in enumerate(BUDGETS)], 1)
        err = (W[:, None]*actions).sum(-1)-b
        maxerr = max(maxerr, float(err.abs().max()))
        assert maxerr < 1.e-9
        # Independent pairwise point check includes exact tied mass at the boundary.
        s = (scores[0]*1.e12).round()
        higher = (s[:, None, :] > s[:, :, None]).double() @ W[0]
        same = (s[:, None, :] == s[:, :, None]).double() @ W[0]
        expected = ((b[:, None]-higher)/same).clamp(0, 1)
        torch.testing.assert_close(actions[0], expected, atol=1.e-9, rtol=0.)
        gain = (W[:, None]*(actions-b[None, :, None])) @ delta
        actual = (W[:, None]*((1-actions)*hidden+actions*shown)).sum(-1)
        torch.testing.assert_close(random-actual, gain, atol=1.e-10, rtol=0.)
        gains[name] = gain.cpu().numpy()
        crps[name] = actual.cpu().numpy()
    return dict(gains=gains, crps=crps, random=random.cpu().numpy(),
                reader={k: v.cpu().numpy() for k, v in reader.items()}, quota_error=maxerr)


def ci(values):
    assert values.shape == (NBOOT+1,) and np.isfinite(values).all()
    return [float(values[0]), *np.quantile(values[1:], [.025, .975]).tolist()]


def grid(array):
    return np.column_stack((array, array.mean(1)))


def summarize(data, counts, out):
    assert sum(counts) == 132
    rows, foldrows, contrasts, readers = [], [], [], []
    aggregate, reader_total = {}, {}
    for mode, folds in data.items():
        def average(cols):
            return sum(n/132*v for n, v in zip(counts, cols))

        raw = {k: average([t["reader"][k] for t in folds]) for k in folds[0]["reader"]}
        raw["reduction_percent"] = 100*raw["delta"]/raw["hidden"]
        reader_total[mode] = raw
        readers.extend([[mode, k, *ci(v)] for k, v in raw.items()])
        random = grid(average([t["random"] for t in folds]))
        for name in folds[0]["gains"]:
            gain, crps = [grid(average([t[m][name] for t in folds])) for m in ("gains", "crps")]
            aggregate[mode, name] = (gain, crps)
            for i, point in enumerate(POINTS):
                rows.append([mode, name, point, *ci(gain[:, i]), *ci(crps[:, i]), *ci(random[:, i])])
                for j, (n, fold) in enumerate(zip(counts, folds)):
                    foldrows.append([mode, name, point, j, n, grid(fold["gains"][name])[0, i],
                                     grid(fold["crps"][name])[0, i]])
    if "blind" in data:
        for k, v in reader_total["blind"].items():
            readers.append(["blind_minus_known", k, *ci(v-reader_total["known"][k])])
    for (mode, name), (gain, crps) in aggregate.items():
        pairs = []
        if name != "full":
            pairs.append(((mode, "full"), (mode, name)))
        if mode == "blind":
            pairs.append(((mode, name), ("known", name)))
        for left, right in pairs:
            L, R = aggregate[left], aggregate[right]
            for i, point in enumerate(POINTS):
                dif = [grid(x["gains"][left[1]]-y["gains"][right[1]])[0, i]
                       for x, y in zip(data[left[0]], data[right[0]])]
                wins = sum(v > 1.e-10 for v in dif)
                losses = sum(v < -1.e-10 for v in dif)
                contrasts.append([*left, *right, point, *ci(L[0][:, i]-R[0][:, i]),
                                  *ci(L[1][:, i]-R[1][:, i]), wins, losses, 5-wins-losses])
    write_csv(out/"gains.csv", "mode policy budget gain low high crps crps_low crps_high "
              "random_crps random_low random_high", rows)
    write_csv(out/"folds.csv", "mode policy budget fold patients gain crps", foldrows)
    write_csv(out/"contrasts.csv", "left_mode left_policy right_mode right_policy budget "
              "gain_diff low high crps_diff crps_low crps_high wins losses ties", contrasts)
    write_csv(out/"reader.csv", "mode metric estimate low high", readers)
    return aggregate


def verify_known(ref, aggregate, entries):
    """Cross-check primary point estimates, all bootstrap limits and the tuned constant."""
    original = json.loads((ref/"mechanism.json").read_bytes())
    idx = [original["budgets"].index(h) for h in BUDGETS]
    for row, old in zip(entries, original["folds"]):
        mixes = old["four"]["mixtures"]
        np.testing.assert_allclose(row["fixed"], mixes["best_fixed"][0], rtol=0, atol=1.e-12)
        np.testing.assert_allclose(row["weights"]["full"], np.array(mixes["joint"])[idx],
                                   rtol=0, atol=1.e-12)
    comparisons = []
    for file in ("budgets.csv", "summary.csv"):
        with (ref/file).open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if (r["mode"], r["family"]) != ("window", "four"):
                    continue
                if file == "summary.csv" and r["grid"] != "main":
                    continue
                h = int(r["budget"]) if file == "budgets.csv" else "mean"
                name = "full" if r["policy"] == "joint" else r["policy"]
                if h not in POINTS or ("known", name) not in aggregate:
                    continue
                v = aggregate["known", name][0][:, POINTS.index(h)]
                expected = [float(r[k]) for k in ("gain", "low", "high")]
                comparisons.append(np.abs(np.array(ci(v))-expected))
                if name == "full":
                    d = v-aggregate["known", "best_fixed"][0][:, POINTS.index(h)]
                    expected = [float(r[k]) for k in ("vs_fixed", "fixed_low", "fixed_high")]
                    comparisons.append(np.abs(np.array(ci(d))-expected))
    errors = np.array(comparisons)
    assert errors.shape == (40, 3) and errors.max() < 1.e-9, (errors.shape, errors.max())
    return dict(archived_values=int(errors.size), max_archive_error=float(errors.max()))


@torch.no_grad()
def run(args):
    if not __debug__:
        raise RuntimeError("Protocol checks require assertions")
    os.umask(0o077)
    base, blind = args.archive.resolve(), args.blind.resolve()
    out = args.out.resolve() if args.out else HERE/args.mode
    out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.05)
    torch.set_float32_matmul_precision("highest")
    a = cohort(base)
    sources = {"known": (base/KNOWN/"large_PRIVATE", base/UPGRADE/"work_PRIVATE")}
    if args.mode == "both":
        sources["blind"] = (blind/"large_PRIVATE", blind/"work_PRIVATE")
    states, entries = {}, {}
    for mode, (src, work) in sources.items():
        with np.load(base/INPUT, allow_pickle=False) as raw:
            q = raw["q"] if mode == "known" else raw["q"][:, 1:].copy()
        args_for_fit = dict(a, query=q)
        states[mode], entries[mode] = [], []
        for j in range(5):
            state, info = lock_fold(args_for_fit, src, work, j, mode == "blind")
            states[mode].append(state)
            entries[mode].append(info)
            print("locked", mode, j, flush=True)
    manifest = dict(budgets=BUDGETS, experts=EXPERTS, folds=entries,
                    scripts={f: digest(HERE/f) for f in ("selector_ablation.py", "run_ablation.py")})
    write_json(out/"locks.json", manifest)
    sha = digest(out/"locks.json")
    print("all locked", sha, flush=True)
    # Resolve evaluation outcomes only after every score and gate has been sealed.
    os.environ["VW_BASE"] = str(base)
    modules = blind if (blind/"joint.py").is_file() else base/KNOWN
    sys.path[:0] = [str(modules), str(base/"veriworld_20261216_r2")]
    from joint import full_replay
    assert digest(base/KNOWN/"full_PRIVATE.npz") == "ebae682279c85e18e2f9ec383b85472b8918c5ffef378e1abf4967b482bd1b93"
    with np.load(base/INPUT, allow_pickle=False) as raw:
        target = dict(y=raw["y"])
    counts, data = [], {k: [] for k in sources}
    for j in range(5):
        n, W = samples(a, j)
        counts.append(n)
        for mode, (src, _) in sources.items():
            state, entry = states[mode][j], entries[mode][j]
            assert sealed_digest(**state) == entry["scores_sha256"]
            file = src/f"o{j}_PRIVATE.pt"
            assert digest(file) == entry["cache_hashes"][j][0]
            t = torch.load(file, weights_only=False, map_location="cuda")
            hidden, shown = full_replay(t, target)
            data[mode].append(replay(state, W, hidden, shown, t["x"]["V"]))
    aggregate = summarize(data, counts, out)
    checks = verify_known(base/MECHANISM, aggregate, entries["known"])
    assert digest(out/"locks.json") == sha
    checks.update(locks_sha256=sha, patients=sum(counts), windows=len(a["pid"]),
                  resamples=NBOOT, modes=list(sources), peak_MiB=torch.cuda.max_memory_allocated()//2**20,
                  max_quota_error=max(t["quota_error"] for folds in data.values() for t in folds),
                  hashes={f: digest(out/f) for f in ("gains.csv", "folds.csv", "contrasts.csv", "reader.csv")})
    write_json(out/"verify.json", checks)
    print("verified", json.dumps(checks), flush=True)
    for mode in sources:
        for k in (*ABLATIONS, "best_fixed", "history_only", "timing_only"):
            print(mode, k, np.round(ci(aggregate[mode, k][0][:, -1]), 6), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("known", "both"), required=True)
    parser.add_argument("--archive", type=Path, default=HERE.parent.parent)
    parser.add_argument("--blind", type=Path, default=HERE.parent/"blind")
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
