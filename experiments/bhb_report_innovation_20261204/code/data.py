from collections import Counter
import gzip
from pathlib import Path
import pickle

import numpy as np
import torch

from branch import EXPERIMENT, log_moments, transport

SEEDS = (1204, 4921, 7351)
CACHE = Path("tmp") / EXPERIMENT
LARGE = Path("tmp/bhb_large_pretrain_20261204")
ROUTER = Path("tmp/bhb_sparse_routing5_20261204")
FIXED = Path("tmp/bhb_fixed_risk_five_20261204")
OUT = Path("现在的研究工作/实验结果") / EXPERIMENT


def t(arr):
    return torch.as_tensor(arr, device="cuda", dtype=torch.float64)


def rows(path):
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def weights(keys):
    count = Counter((r["pid"], r["target"]) for r in keys)
    targets = Counter(p for p, _ in count)
    w = np.array([1/(len(targets)*targets[r["pid"]]*count[r["pid"], r["target"]]) for r in keys])
    np.testing.assert_allclose(w.sum(), 1)
    return w


def counts(keys):
    return dict(patients=len({r["pid"] for r in keys}), targets=len({r["target"] for r in keys}),
                windows=len({(r["pid"],r["win"]) for r in keys}), rows=len(keys))


def law(z, name, ix):
    return tuple(t(z[name+"_"+k][ix]) for k in "wms")


def training():
    keys = rows(LARGE / "train-B-keys_PRIVATE.gz")
    with np.load(ROUTER / "train-B-meta_PRIVATE.npz") as z:
        folds, natural = z["fold"], z["natural"].astype(bool)
    with np.load(LARGE / "train-B.npz") as z:
        y = t(z["y"][natural])
    assert np.array_equal(natural, [r["mode"]=="natural" for r in keys])
    keys = [r for r, keep in zip(keys, natural) if keep]
    assert all(len({fold for rr,fold in zip(keys,folds[natural]) if rr["pid"]==r["pid"]})==1 for r in keys)
    order = np.concatenate([np.flatnonzero(folds==k) for k in range(3)]).argsort()
    refs = []
    for name in ("moments", "read_moments"):
        blocks = []
        for k in range(3):
            with np.load(CACHE/f"ncd-fold{k}_PRIVATE.npz") as z:
                np.testing.assert_array_equal(z["rows"],np.flatnonzero(folds==k))
                blocks.append(z[name])
        refs.append(t(np.concatenate(blocks)[order][natural]))
    blind, read = refs
    assert (blind[:,1]>0).all() and (read[:,1]>0).all()
    laws = []
    for i, seed in enumerate(SEEDS):
        pieces = []
        for k in range(3):
            with np.load(CACHE/f"{seed}-main-{k}-oof_PRIVATE.npz") as z:
                pieces.append({name:z[name] for name in z.files})
        merged = {name:np.concatenate([v[name] for v in pieces])[order][natural] for name in pieces[0]}
        a, r = [law(merged, name, slice(None)) for name in ("blind", "read")]
        source = torch.cat(log_moments(a), 1)
        calibrated = tuple(transport(d, source, blind) for d in (a,r))
        # Verify fold, seed, and row alignment against the older, independently generated OOF readout.
        w,m,s = calibrated[1]
        prob = (w*torch.special.ndtr((m-np.log(3))/s)).sum(1).cpu().numpy()
        with np.load("tmp/bhb_brier_pool_20261204/oof-risk_PRIVATE.npz") as z:
            np.testing.assert_allclose(prob,z["selective"][i],atol=1e-5,rtol=0)
            np.testing.assert_allclose(torch.special.ndtr((read[:,0]-np.log(3))/read[:,1]).cpu(),z["NCDSSM-NL"][i],atol=1e-8,rtol=0)
        laws.append(calibrated)
    return keys, y, folds[natural], blind, read, laws


def evaluation(split):
    if split=="dev":
        keys = rows(LARGE/"inner_validation-B-keys_PRIVATE.gz")
        with np.load(LARGE/"inner_validation-B.npz") as z:
            labels = z["y"].astype(float)
    else:
        keys, labels = rows(Path("tmp/bhb_equal_pool_holdout_20261204/endpoints_PRIVATE.gz"))
        labels = np.asarray(labels, dtype=float)
    mask = np.array([r["mode"]=="natural" for r in keys])
    keys = [r for r,keep in zip(keys,mask) if keep]
    with np.load(FIXED/f"{split}-B-reference_PRIVATE.npz") as z:
        blind, read = t(z["blind"][mask]), t(z["read"][mask])
    laws = []
    for seed in SEEDS:
        with np.load(FIXED/f"{seed}-{split}-B_PRIVATE.npz") as z:
            laws.append((law(z,"blind",mask),law(z,"read",mask)))
    return keys,t(labels[mask]),blind,read,laws,mask
