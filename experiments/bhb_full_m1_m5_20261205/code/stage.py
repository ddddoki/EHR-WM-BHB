"""Create patient-equal weights and patient-exclusive meta-fold memberships locally."""
from collections import Counter
import gzip,hashlib,json,pickle
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
NAME=json.loads((HERE/"protocol.json").read_text("utf8"))["run"]
TMP=Path("tmp")/NAME
TMP.mkdir(parents=True,exist_ok=True)
out={}
for task in "AB":
    with gzip.open(f"tmp/bhb_large_pretrain_20261204/train-{task}-keys_PRIVATE.gz","rb") as f:keys=pickle.load(f)
    with np.load(f"tmp/bhb_sparse_routing5_20261204/train-{task}-meta_PRIVATE.npz") as z:
        fold=z["fold"]; mask=(~z["keep"].astype(bool) if task=="A" else z["natural"].astype(bool))
    assert np.array_equal(mask,[r["mode"]!="keep" if task=="A" else r["mode"]=="natural" for r in keys])
    sub=[r for r,yes in zip(keys,mask) if yes]
    count=Counter((r["pid"],r["target"]) for r in sub);n=Counter(i for i,t in count)
    w=np.array([1/(len(n)*n[r["pid"]]*count[r["pid"],r["target"]]) for r in sub])
    allblocks=np.array([hashlib.sha256(("bhb-v1:"+str(r["pid"])).encode()).digest()[0]%2 for r in keys])
    parts=allblocks[mask]
    for k in range(3):
        ids=np.flatnonzero(fold[mask]==k)
        people=sorted({sub[i]["pid"] for i in ids})
        assert all(len({v for r,v in zip(sub,fold[mask]) if r["pid"]==pid})==1 for pid in people)
        assert set(parts[ids])=={0,1}
    out.update({task+"_mask":mask,task+"_weights":w,task+"_fold":fold[mask],task+"_block":parts,task+"_allblock":allblocks})
    print(task,len(sub),len(n),len(count),len({(r["pid"],r["win"]) for r in sub}))
np.savez_compressed(TMP/"folds_PRIVATE.npz",**out)
