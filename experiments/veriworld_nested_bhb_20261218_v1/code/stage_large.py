"""Local-only BHB staging for full training. Never transfer raw identifiers or original dates.

The only link across P/A/B is 'person'. Values 0..131 exactly reproduce pid in the
cohort NPZ. Fold -1 identifies training-only auxiliary patients. Other folds match
that same cohort on *all* tasks, including non-natural rows and duplicate views.
Select persons before fitting any transformation, pretraining, or supervision.

x[...,0:4] is (relative availability / 72h, analyte 1..5, affine-scaled value,
log1p(delay in hours) / 4). Channels 1,2 are log glucose/BHB, 3..5 are Na,
Cl and bicarbonate. Padding is zero. q is (target, panel draw, release) / 12h.
panel is affine-scaled channels 3..5. y is raw BHB. fval, ftime, fmask are
future non-BHB targets ordered 1,3,4,5, relative time /12h and valid flags.
No historical clipping was applied to scaled values. In every fit, standardize
x[...,2] using training P events of each channel, population std floored at
0.05 in the original affine units (train.py:transforms), leaving padding zero.
Apply the same channel shifts/scales to panel and fval. Rescale w to mean 1
after each training selection. Only B_ix >= 0 may enter evaluation, where
B_ix is the position in input_PRIVATE.npz. Evaluation weights come from that
file, not from B_w (the training patient/window/target/view weight).
"""
from collections import Counter
from pathlib import Path
import gzip
import json
import pickle
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PRE = BASE / "bhb_large_pretrain_20261204"
META = BASE / "bhb_sparse_routing5_20261204"
OUTER = BASE / "bhb_fixed_risk_five_20261204"


def read(path):
    # Inputs are trusted, private local artifacts from the original pipeline.
    with gzip.open(path, "rb") as src:
        return pickle.load(src)


def arrays(path):
    with np.load(path, allow_pickle=False) as src:
        return {k: src[k] for k in src.files}


def weights(rows):
    # Original prepare.py weights: patient -> origin -> target -> replicate.
    keys = [(r["pid"], r["win"], r["target"]) for r in rows]
    copies = Counter(keys)
    targets = Counter((p, w) for p, w, _ in copies)
    wins = Counter(p for p, _ in targets)
    return np.asarray([
        len(rows) / (len(wins)*wins[p]*targets[p, w]*copies[p, w, t])
        for p, w, t in keys
    ], np.float32)


def main():
    cohort = arrays(BASE / "veriworld_wm_20261217_v1" / "input_PRIVATE.npz")
    outer = list(read(OUTER / "outer-rows_PRIVATE.gz")["B"])
    labels, y_outer = read(BASE / "bhb_equal_pool_holdout_20261204" / "endpoints_PRIVATE.gz")
    assert len(outer) == len(labels) == 47
    assert all(all(row[k] == v for k, v in key.items()) for row, key in zip(outer, labels))
    assert np.allclose(y_outer, cohort["y"][:47])
    train = {t: list(read(PRE / f"train-{t}-keys_PRIVATE.gz")) for t in "PAB"}
    study = outer + [r for r in train["B"] if r["mode"] == "natural"]
    assert len(study) == 194 and all(r["mode"] == "natural" for r in study)
    pt, draw = {}, {}
    pid = np.array([pt.setdefault(r["pid"], len(pt)) for r in study])
    did = np.array([draw.setdefault((r["pid"], r["target"]), len(draw)) for r in study])
    assert len(pt) == 132 and len(draw) == 135 and len(set(pid[:47])) == 30
    assert np.array_equal(pid, cohort["pid"]) and np.array_equal(did, cohort["draw"])
    assert set(pid[:47]).isdisjoint(pid[47:])
    folds = np.random.default_rng(20261217).permutation(132) % 5
    assert np.array_equal(folds[pid], cohort["fold"])
    original = {r["pid"] for r in train["P"]}
    assert original.isdisjoint(r["pid"] for r in outer)
    assert all({r["pid"] for r in train[t]} <= original for t in "AB")
    for r in train["P"]:
        pt.setdefault(r["pid"], len(pt))
    assert len(pt) == 620
    split = np.full(len(pt), -1, dtype=np.int64)
    split[:132] = folds
    archive = {}
    for task in "PAB":
        rows = train[task][:]
        d = arrays(PRE / f"train-{task}.npz")
        meta = arrays(META / f"train-{task}-meta_PRIVATE.npz")
        d.update({k: meta[k] for k in ("group", "draw", "natural", "keep")})
        assert all(len(v) == len(rows) for v in d.values())
        assert np.allclose(d["w"], weights(rows))
        for key in ("natural", "keep"):
            assert np.array_equal(d[key], [r["mode"] == key for r in rows])
        if task == "B":
            # Append only the original held-out natural B rows, never auxiliary
            # A/P tasks or unverified future targets from the old holdout.
            extra = arrays(OUTER / "outer-B-input_PRIVATE.npz")
            ix = np.full(len(rows), -1, dtype=np.int64)
            ix[d["natural"]] = np.arange(len(outer), len(study))
            pad = d["x"].shape[1] - extra["x"].shape[1]
            assert pad >= 0
            for key in ("x", "group", "draw"):
                padding = [(0, 0), (0, pad)] + ([(0, 0)] if key == "x" else [])
                extra[key] = np.pad(extra[key], padding)
            extra["y"] = np.asarray(y_outer, np.float32)
            extra["natural"] = np.ones(len(outer), bool)
            rows.extend(outer)
            for k, v in list(d.items()):
                tail = extra.get(k)
                if tail is None:
                    assert k in ("w", "fval", "ftime", "fmask", "keep")
                    tail = np.zeros((len(outer), *v.shape[1:]), dtype=v.dtype)
                d[k] = np.concatenate([v, tail.astype(v.dtype, copy=False)], axis=0)
            d["w"] = weights(rows)
            d["ix"] = np.r_[ix, np.arange(len(outer))]
        d["person"] = np.asarray([pt[r["pid"]] for r in rows], dtype=np.int64)
        d["fold"] = split[d["person"]]
        assert np.array_equal(d["fold"] < 0, d["person"] >= 132)
        assert all(np.isfinite(v).all() and v.dtype.kind in "fbi" for v in d.values())
        valid = d["x"][:, :, 1] > 0
        assert all(np.array_equal(d[k] > 0, valid) for k in ("draw", "group"))
        assert np.all(d["x"][:, :, 0][valid] <= 0)
        assert np.allclose(np.bincount(d["person"], weights=d["w"])[np.unique(d["person"])],
                           len(rows) / len(set(d["person"])))
        print(task, "shape", d["x"].shape, "unique patients", len(set(d["person"])),
              "auxiliary", len(set(d["person"][d["fold"] < 0])))
        archive.update({f"{task}_{k}": v for k, v in d.items()})
    # Verify each evaluated window against a separately built source.
    ix = archive["B_ix"]
    order = np.flatnonzero(ix >= 0)
    order = order[np.argsort(ix[order])]
    assert np.array_equal(ix[order], np.arange(len(study)))
    assert np.array_equal(archive["B_natural"], ix >= 0)
    for src, dst in (("person", "pid"), ("fold", "fold"), ("q", "q"), ("y", "y")):
        assert np.allclose(archive["B_" + src][order], cohort[dst])
    stats = json.loads((PRE / "cohort.json").read_text())
    mu, sd = np.asarray(stats["norm_mu"]), np.asarray(stats["norm_sd"])
    expected = (cohort["panel"] - mu[2:]) / sd[2:]
    assert np.allclose(archive["B_panel"][order], expected, atol=1e-5, rtol=1e-5)
    x, draw = archive["B_x"][order], archive["B_draw"][order]
    assert not (x[:, :, 1] == 2).any()
    density = np.asarray([len(set(g[r[:, 1] > 0])) for r, g in zip(x, draw)])
    denfile = HERE / "density_PRIVATE.npy"
    if denfile.exists():
        assert np.array_equal(density, np.load(denfile, allow_pickle=False))
    # Every possible inner and outer exclusion applies to all stages.
    for outer_fold in range(5):
        for inner_fold in range(5):
            test = set(pid[np.isin(cohort["fold"], [outer_fold, inner_fold])])
            for t in "PAB":
                dperson = archive[t + "_person"]
                dfit = ~np.isin(archive[t + "_fold"], [outer_fold, inner_fold])
                assert test.isdisjoint(dperson[dfit])
                assert set(dperson[~dfit]) <= test
    destination = HERE / "full_PRIVATE.npz"
    np.savez_compressed(destination, **archive)
    check = arrays(destination)
    assert set(check) == set(archive)
    assert all(np.array_equal(check[key], archive[key]) for key in archive)
    print("All cohort, label, split and round-trip checks passed. Bytes", destination.stat().st_size)


if __name__ == "__main__":
    main()

