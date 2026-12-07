"""Stage split-checked frozen inputs on CPU. No model fitting or inference."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4];TMP=ROOT/"tmp";OUT=TMP/HERE.name
BASE=TMP/"bhb_fixed_three_prior_20261205";PRE=TMP/"bhb_b3_two_selectors_20261207"
SEEDS=(1204,4921,7351)


def read(path):
    with gzip.open(path,"rb") as f:return pickle.load(f)


def key(r):return tuple(r[k] for k in ("pid","win","target","mode"))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    a=read(TMP/"bhb_large_pretrain_20261204/train-B-keys_PRIVATE.gz")
    all_outer=read(TMP/"bhb_fixed_risk_five_20261204/outer-rows_PRIVATE.gz")["B"]
    ix=np.array([r["mode"]=="natural" for r in all_outer])
    t=[r for r in a if r["mode"]=="natural"];v=[r for r in all_outer if r["mode"]=="natural"]
    assert not {r["pid"] for r in t}&{r["pid"] for r in v}
    assert (len(t),len(v),len({r["pid"] for r in t}),len({r["pid"] for r in v}))==(147,47,102,30)
    assert len(set(key(r) for r in v))==47 and len({r["target"] for r in v})==31
    def pat(rows):return np.unique([r["pid"] for r in rows],return_inverse=True)[1]
    def weight(rows):
        from collections import Counter
        windows=Counter((r["pid"],r["target"]) for r in rows)
        endpoints=Counter(p for p,y in windows)
        return np.asarray([1/(len(endpoints)*endpoints[r["pid"]]*windows[r["pid"],r["target"]]) for r in rows])
    store={}
    with np.load(PRE/"teacher_PRIVATE.npz",allow_pickle=False) as z:
        fold=z["fold"];store.update(gain=z["gain"],fold=fold,person=pat(t),weight=weight(t))
        for seed in SEEDS:
            ck=torch.load(PRE/f"teacher-{seed}_PRIVATE.pt",map_location="cpu",weights_only=True)
            np.testing.assert_equal(ck["fold"].numpy(),fold)
            np.testing.assert_allclose(ck["y"].numpy(),z["y"])
            np.testing.assert_allclose(ck["panel"].numpy(),z["panel"])
            for i,x in enumerate(ck["law"]):store[f"{seed}_law{i}"]=x.numpy()
            for k in ("w","m","b","t","off"):store[f"{seed}_{k}"]=ck["geom"][k].numpy()
    assert all(len(set(fold[pat(t)==p]))==1 for p in np.unique(pat(t)))
    np.savez_compressed(OUT/"train_PRIVATE.npz",**store)
    with np.load(BASE/"outer-fixed_PRIVATE.npz") as z:
        old=z["policy"][ix];gain=(z["blind"]-z["read"])[ix]
    blind={"ix":ix,"M3":old,"person":pat(v),"weight":weight(v)}
    for name in ("OracleImitator","EIG-Cost"):
        with np.load(PRE/f"{name}_PRIVATE.npz") as z:
            assert list(map(tuple,z["keys"]))==[key(r) for r in v]
            blind[name]=z["score"]
    extra=read(TMP/"bhb_fixed_risk_five_20261204/outer-extra_PRIVATE.gz")
    eddi=np.asarray([extra["EDDI",s] for s in SEEDS]).mean(0)
    blind["EDDI"]=eddi[ix] if len(eddi)==len(ix) else eddi
    events=[[(tm,j,x) for tm,values in r["seq"] for j,x in enumerate(values) if x is not None] for r in v]
    assert all(tm<=0 for row in events for tm,j,x in row)
    dense=np.zeros((len(v),max(map(len,events)),3))
    for i,row in enumerate(events):
        if row:dense[i,:len(row)]=row
    blind.update(events=dense,n_events=np.array(list(map(len,events))),times=np.asarray([[r["ps"]]*3+[r["t"]] for r in v]))
    ck=torch.load(TMP/"bhb_five/MTGP-B.pt",weights_only=True,map_location="cpu")
    for k in ("bias","factor","raw_noise","log_length"):blind["gp_"+k]=ck["state"][k].numpy()
    blind["gp_mu"]=np.asarray(ck["mu"]);blind["gp_sd"]=np.asarray(ck["sd"])
    np.savez_compressed(OUT/"outer_blind_PRIVATE.npz",**blind)
    targets,labels=read(TMP/"bhb_equal_pool_holdout_20261204/endpoints_PRIVATE.gz")
    assert [key(r) for r in v]==[key(r) for r in targets if r["mode"]=="natural"]
    # Only outcome-bearing file for this run's outer comparison.
    np.savez_compressed(OUT/"outer_gain_PRIVATE.npz",gain=gain)
    protocol=json.loads((HERE.parent/"bhb_fixed_three_prior_20261205/protocol.json").read_bytes())
    results=HERE.parents[3]/"实验结果"/PRE.name
    with (results/"outer_b3_paired.csv").open(encoding="utf-8-sig") as f:
        controls={r["method"]:float(r["score"]) for r in csv.DictReader(f) if r["comparator"]=="Random"}
    inputs={k:hashlib.sha256((OUT/k).read_bytes()).hexdigest() for k in ("train_PRIVATE.npz","outer_blind_PRIVATE.npz","outer_gain_PRIVATE.npz")}
    (OUT/"input_audit.json").write_text(json.dumps(dict(controls=controls,weights=protocol["weights"],files=inputs),indent=2))
    print("Verified patient-disjoint inputs: train 102 patients/147 windows; outer 30 patients/47 windows.")


if __name__=="__main__":prepare()
