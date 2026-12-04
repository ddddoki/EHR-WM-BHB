"""Compare old and new realized report-value labels, only in archived training folds."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

NAME = "bhb_m1_m5_design_20261204"
ROOT = Path("现在的研究工作")
OPS = ROOT / "DKA血酮预测/研究文档/operations"
RESULTS = ROOT / "实验结果"
PREVIOUS = "bhb_report_innovation_20261204"
sys.path.insert(0, str(OPS / PREVIOUS))
from data import CACHE, ROUTER, SEEDS, training, weights
from branch import crps, predict


def correlation(a, b, w):
    x, y = a - w @ a, b - w @ b
    return float((w @ (x*y)) / np.sqrt((w @ x**2)*(w @ y**2)))


@torch.no_grad()
def main():
    keys, y, folds, ref0, ref1, laws = training()
    fit = json.loads((RESULTS / PREVIOUS / "fit.json").read_bytes())
    coeff = {r["fold"]: y.new_tensor(r["coefficients"]) for r in fit["folds"]}
    with np.load(ROUTER / "train-B-meta_PRIVATE.npz") as z:
        allfold, natural = z["fold"], z["natural"].astype(bool)
    order = np.concatenate([np.flatnonzero(allfold==k) for k in range(3)]).argsort()
    raw, retained = [], []
    for seed, (prior, old_read) in zip(SEEDS, laws):
        pieces = []
        for k in range(3):
            with np.load(CACHE / f"{seed}-main-{k}-oof_PRIVATE.npz") as z:
                pieces.append({n:z[n] for n in z.files})
        def raw_law(arm):
            return tuple(y.new_tensor(np.concatenate([z[arm+"_"+j] for z in pieces])[order][natural]) for j in "wms")
        raw.append((crps(raw_law("blind"),y)-crps(raw_law("read"),y)).cpu().numpy())
        gain = torch.empty_like(y)
        for k in range(3):
            ix = torch.as_tensor(folds==k,device=y.device)
            a, b = (tuple(v[ix] for v in law) for law in (prior,old_read))
            post = predict(a,(b,ref0[ix],ref1[ix]),coeff[k])
            gain[ix] = crps(a,y[ix])-crps(post,y[ix])
        retained.append(gain.cpu().numpy())
    a,b = np.mean(raw,axis=0),np.mean(retained,axis=0)
    w = weights(keys)
    opposite = a*b<0
    report = dict(patients=len({r["pid"] for r in keys}),windows=len(keys),
                  distinct_targets=len({r["target"] for r in keys}),seeds=list(SEEDS),
                  old_gain=float(w@a),retained_gain=float(w@b),
                  opposite_windows=int(opposite.sum()),patient_weighted_opposite=float(w@opposite),
                  opposite_both_abs_gt_001=int((opposite & (abs(a)>.01) & (abs(b)>.01)).sum()),
                  patient_weighted_pearson=correlation(a,b,w),
                  per_seed_correlations=[correlation(x,z,w) for x,z in zip(raw,retained)])
    assert (report["patients"],report["windows"],report["distinct_targets"])==(102,147,104)
    folder = RESULTS / NAME
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"training_label_audit.json").write_text(json.dumps(report,indent=2)+"\n","utf8")
    print(json.dumps(report))

if __name__=="__main__":
    main()
