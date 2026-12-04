"""Build the meta-learner's training inputs only, in the archived cross-fit row order."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np
from risk_gate import case_features

HERE=Path(__file__).resolve().parent
TMP=Path("tmp")/HERE.name
LARGE=Path("tmp/bhb_large_pretrain_20261204")
POOL=Path("tmp/bhb_brier_pool_20261204")
ROUTER=Path("tmp/bhb_sparse_routing5_20261204")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(r):
    return tuple(r[k] for k in ("pid","win","target","mode"))


def get_features(rows):
    a=[]
    for r in rows:
        if r["mode"]!="natural" or r["arm"]!="read" or r["task"]!="B":
            raise ValueError("Expected natural report-read B case")
        t,values=r["seq"][-1]
        assert t==r["c"] and values==(None,None,*r["px"])
        a.append(case_features(r["seq"][:-1],r["px"],t))
    return np.array(a,dtype=float)


def weights(keys):
    freq=Counter((r["pid"],r["target"]) for r in keys)
    within=Counter(p for p,t in freq)
    return np.array([1/(len(within)*within[r["pid"]]*freq[r["pid"],r["target"]]) for r in keys])


def main():
    TMP.mkdir(exist_ok=True,parents=True)
    with gzip.open("tmp/bhb_five/cases_PRIVATE.pgz","rb") as f:
        train=pickle.load(f)[0]
    archive=[r for r in train if r["task"]=="B" and r["arm"]=="read" and r["mode"]=="natural"]
    with gzip.open(LARGE/"train-B-keys_PRIVATE.gz","rb") as f:
        all_keys=pickle.load(f)
    with np.load(ROUTER/"train-B-meta_PRIVATE.npz") as d:
        ix=d["natural"].astype(bool)
        fold=d["fold"][ix]
    keys=[r for i,r in enumerate(all_keys) if ix[i]]
    assert [key(r) for r in keys]==[key(r) for r in archive]
    assert len(keys)==len(set(map(key,keys)))==147
    pts={r["pid"] for r in keys}
    assert len(pts)==102
    assert all(len(set(fold[i] for i,r in enumerate(keys) if r["pid"]==p))==1 for p in pts)
    with np.load(LARGE/"train-B.npz") as raw:
        np.testing.assert_array_equal(raw["y"][ix],np.asarray([r["y"] for r in archive],np.float32))
    oof_file=POOL/"oof-risk_PRIVATE.npz"
    with np.load(oof_file) as f:
        ps=f["selective"].copy()
        pn=f["NCDSSM-NL"].copy()
        np.testing.assert_allclose(f["equal_pool"],.5*(ps+pn),atol=1e-12,rtol=0)
        np.testing.assert_array_equal(pn,np.broadcast_to(pn[0],ps.shape))
    assert ps.shape==pn.shape==(3,len(keys)) and all(((v>=0)&(v<=1)).all() for v in (ps,pn))
    weight=weights(keys)
    np.testing.assert_allclose(weight.sum(),1.)
    yy=np.array([r["y"]>=3 for r in archive],dtype=float)
    path=TMP/"train_PRIVATE.npz"
    np.savez_compressed(path,x=get_features(archive),ps=ps,pn=pn[0],y=yy,w=weight)
    meta=dict(patients=len(pts),rows=len(keys),targets=len({r["target"] for r in keys}),
              high_targets=len({r["target"] for r in archive if r["y"]>=3}),oof_sha256=digest(oof_file),
              training_sha256=digest(path),protocol_sha256=digest(HERE/"protocol.json"))
    (TMP/"training_inputs.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)

if __name__=="__main__":
    main()
