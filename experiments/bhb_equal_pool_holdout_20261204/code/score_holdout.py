"""Evaluate only the preregistered natural-history post-report paired comparisons."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import pickle
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TMP = Path("tmp")/HERE.name
OUT = Path("现在的研究工作/实验结果")/HERE.name
sys.path[:0] = [str(HERE.parent/p) for p in ("bhb_brier_pool_20261204","bhb_large_pretrain_20261204")]
from risk_pool import BrierPool
from score_round import patient_weights, score_dist
from infer_read import PostReportForecaster

METRICS = ("crps","brier")
NAMES = ("selective","NCDSSM-NL","equal_pool")
SEEDS = (1204,4921,7351)


def write_table(name,rows):
    with (OUT/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dev_reference_check():
    path = Path("tmp/bhb_five")
    predictor = PostReportForecaster(path/"NCDSSM-NL-B.pt",.5)
    with gzip.open(path/"cases_PRIVATE.pgz","rb") as f:
        _,dev,_,_ = pickle.load(f)
    key = lambda r: tuple(r[k] for k in ("pid","win","target","mode","arm"))
    archived = {key(r):r["crps"] for r in json.loads((path/"NCDSSM-NL-B-pred_PRIVATE.json").read_bytes())}
    errors = {}
    for arm in ("blind","read"):
        rows = [r for r in dev if r["task"]=="B" and r["arm"]==arm and r["mode"]=="natural"]
        ref = predictor.reference(rows) if arm=="blind" else predictor.reference_moments(rows)
        scores = score_dist((np.ones_like(ref[:,:1]),ref[:,:1],ref[:,1:]),np.array([r["y"] for r in rows]))
        errors[arm] = float(np.max(abs(scores["crps"]-[archived[key(r)] for r in rows])))
        assert errors[arm]<2e-4
    return errors


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    input_audit = json.loads((TMP/"input_audit.json").read_bytes())
    audit = json.loads((TMP/"prediction_audit.json").read_bytes())
    assert input_audit["protocol_sha256"]==digest(HERE/"protocol.json") and input_audit["batch_sha256"]==audit["batch_sha256"]
    assert [r["seed"] for r in audit["seeds"]]==list(SEEDS)
    certificate = json.loads(Path("现在的研究工作/实验结果/bhb_sparse_readout_rerun_20261204/三卡运行验收.json").read_bytes())
    for r,prior in zip(audit["seeds"],certificate["seeds"],strict=True):
        assert r["head_sha256"]==prior["readout"]["fit_hash"] and r["backbone_sha256"]==prior["readout"]["backbone_sha256"]
    ncd_error = dev_reference_check()
    with gzip.open(TMP/"endpoints_PRIVATE.gz","rb") as f:
        keys,y = pickle.load(f)
    y = np.asarray(y,dtype=float)
    assert np.isfinite(y).all() and (y>0).all()
    endpoints = {}
    for r,v in zip(keys,y,strict=True):
        assert r["mode"]=="natural"
        assert endpoints.setdefault((r["pid"],r["target"]),v)==v
    patients,idx = np.unique([k["pid"] for k in keys],return_inverse=True)
    w = patient_weights(keys)
    np.testing.assert_allclose(np.bincount(idx,weights=w),1.)
    to_people = lambda x: np.bincount(idx,weights=w*x)
    ref = np.load(TMP/"ncd_read_PRIVATE.npy")
    assert ref.shape==(len(y),2)
    direct = score_dist((np.ones_like(ref[:,:1]),ref[:,:1],ref[:,1:]),y)
    by_model = defaultdict(list)
    per_seed = []
    pool = BrierPool(0.5)
    for a in audit["seeds"]:
        file = TMP/f"{a['seed']}-read_PRIVATE.npz"
        assert digest(file)==a["output_sha256"]
        with np.load(file) as f:
            law = tuple(torch.from_numpy(f[k]).double() for k in "wms")
        assert all(t.shape==(len(y),4) for t in law)
        def evaluate(dist):
            return score_dist(tuple(t.numpy() for t in dist),y)
        selective = evaluate(law)
        pooled = evaluate(pool.read_distribution(law,torch.from_numpy(ref[:,0]),torch.from_numpy(ref[:,1])))
        p = (direct["prob"]+selective["prob"])/2
        np.testing.assert_allclose(pooled["prob"],p,atol=1e-12,rtol=0)
        np.testing.assert_allclose(pooled["brier"],(p-(y>=3))**2,atol=1e-12,rtol=0)
        for name,values in zip(NAMES,(selective,direct,pooled),strict=True):
            scores = np.stack([to_people(values[k]) for k in METRICS],axis=1)
            assert scores.shape==(len(patients),2) and np.isfinite(scores).all()
            by_model[name].append(scores)
            per_seed.append(dict(seed=a["seed"],model=name,**dict(zip(METRICS,scores.mean(0)))))
    means = {m:np.mean(by_model[m],axis=0) for m in NAMES}
    scores = [dict(model=m,**dict(zip(METRICS,v.mean(0)))) for m,v in means.items()]
    rng = np.random.default_rng(20261204)
    draws = rng.integers(len(patients),size=(4000,len(patients)))
    pairs = []
    for control in NAMES[:2]:
        d = means[control]-means["equal_pool"]
        lower,upper = np.quantile(d[draws].mean(axis=1),[.025,.975],axis=0)
        for j,k in enumerate(METRICS):
            pairs.append(dict(candidate="equal_pool",reference=control,metric=k,
                              improvement=d[:,j].mean(),ci_low=lower[j],ci_high=upper[j]))
    write_table("模型评分",scores)
    write_table("配对差值",pairs)
    write_table("种子评分",per_seed)
    fold = json.loads((TMP/"outer_evaluation/verified.json").read_bytes())
    result = dict(patients=len(patients),windows=len(keys),endpoints=len(endpoints),
                  high_endpoints=sum(int(v>=3) for v in endpoints.values()),
                  high_patients=len({p for (p,_),v in endpoints.items() if v>=3}),
                  inner_validation_patients=148,outer_inner_overlap=0,
                  fold_role=fold["role"],fold_assignment_sha256=fold["patient_assignment_sha256"],
                  canonical_records_sha256=fold["canonical_sha256"],
                  ncd_dev_crps_max_abs_error=ncd_error,inputs=input_audit,predictions=audit)
    (OUT/"队列与复现核验.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(dict(counts=[result[k] for k in ("patients","windows","endpoints","high_endpoints","high_patients")],
                          scores=scores,pairs=pairs),ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
