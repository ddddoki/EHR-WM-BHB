"""Rebuild outer A/B inputs with frozen training scales and replay NCDSSM at query time."""
from collections import defaultdict
from datetime import datetime
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OPS=HERE.parent
TMP=Path("tmp")/HERE.name
LARGE=Path("tmp/bhb_large_pretrain_20261204")
PREV=Path("tmp/bhb_equal_pool_holdout_20261204")
PRIV=Path("tmp/bhb_five")
sys.path.insert(0,str(OPS/"bhb_sparse_routing5_20261204"))
import score_five as old
spec=importlib.util.spec_from_file_location("outer_source",OPS/"bhb_equal_pool_holdout_20261204/prepare.py")
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
from reference_adapter import FrozenBlindReference


def dump(name,data):
    with gzip.open(TMP/name,"wb") as f:pickle.dump(data,f)


def outer_rows():
    with gzip.open(TMP/"outer-rows_PRIVATE.gz","rb") as f:data=pickle.load(f)
    with gzip.open(PREV/"endpoints_PRIVATE.gz","rb") as f:keys,labels=pickle.load(f)
    assert [old.casekey(r) for r in data["B"]]==[old.casekey(r) for r in keys]
    data["B"]=[dict(r,y=y) for r,y in zip(data["B"],labels,strict=True)]
    return data


def tensor_a(windows,records,mu,sd):
    rows=[];sequences=[]
    for w in windows:
        targets=[records[k] for k in w["target_record_ids"] if records[k]["analyte"]=="bhb" and records[k]["censoring"]==0 and records[k]["value"]>0]
        if not targets:continue
        cut=datetime.fromisoformat(w["cutoff"])
        history=[records[k] for k in w["history_record_ids"]]
        masked=any(r["analyte"]=="bhb" for r in history)
        groups=defaultdict(lambda:[[] for _ in source.ANALYTES]);events=[]
        for r in history:
            s,t=map(datetime.fromisoformat,(r["sample_time"],r["available_time"]))
            assert s<=t<=cut
            j=source.ANALYTES.index(r["analyte"]);v=r["value"]
            if j==1 or r["censoring"] or (j<2 and v<=0):continue
            v=np.log(v) if j<2 else v;h=(t-cut).total_seconds()/3600
            assert -72<=h<=0
            groups[h][j].append(v)
            events.append(((h,j+1,(v-mu[j])/sd[j],(t-s).total_seconds()/3600),r["specimen_id"] or r["sample_time"],s))
        events.sort(key=lambda z:z[0]);seq=tuple((h,tuple(float(np.mean(a)) if a else None for a in vs)) for h,vs in sorted(groups.items()))
        for r in targets:
            t=(datetime.fromisoformat(r["sample_time"])-cut).total_seconds()/3600
            assert 0<t<=12
            rows.append(dict(task="A",arm="blind",pid=w["patient_id"],win=w["cutoff"],target=r["record_id"],mode="mask" if masked else "natural",
                             seq=seq,ps=None,px=None,t=t,c=0,y=r["value"]))
            sequences.append(events)
    shape=(len(rows),max(1,max(map(len,sequences))))
    x=np.zeros((*shape,4),np.float32);group=np.zeros(shape,np.int16);draw=np.zeros_like(group)
    for i,events in enumerate(sequences):
        gmap,tmap={},{}
        for j,((h,ch,v,lag),g,s) in enumerate(events):
            x[i,j]=h/72,ch,v,np.log1p(lag)/4
            group[i,j]=gmap.setdefault(g,len(gmap)+1);draw[i,j]=tmap.setdefault(s,len(tmap)+1)
    q=np.array([[r["t"]/12,r["t"]/12,0] for r in rows],np.float32)
    panel=np.broadcast_to(-mu[2:]/sd[2:],(len(rows),3)).astype("f")
    return rows,dict(x=x,group=group,draw=draw,q=q,panel=panel)


def main():
    TMP.mkdir(parents=True,exist_ok=True)
    norm=json.loads((LARGE/"cohort.json").read_bytes());mu,sd=map(np.array,(norm["norm_mu"],norm["norm_sd"]))
    with gzip.open(PRIV/"cases_PRIVATE.pgz","rb") as f:train,dev,_,_=pickle.load(f)
    win,rec=source.read_inputs(source.FOLD,"inner_validation")
    rows,tensors=tensor_a(win,rec,mu,sd)
    ra=[r for r in dev if r["task"]=="A" and r["mode"]!="keep"]
    assert rows==ra
    with np.load(LARGE/"inner_validation-A.npz") as z,np.load("tmp/bhb_sparse_routing5_20261204/inner_validation-A-meta_PRIVATE.npz") as m:
        mask=~m["keep"]
        for k,v in tensors.items():
            a=(m if k in m else z)[k][mask]
            if k in ("x","group","draw"):
                assert not a[:,v.shape[1]:].any()
                a=a[:,:v.shape[1]]
            np.testing.assert_array_equal(v,a)
    win,rec=source.extract_outer(PREV/"outer_evaluation")
    ra,outer_a=tensor_a(win,rec,mu,sd)
    keys,y,blind,read,outer_b=source.make_rows(win,rec,mu,sd)
    with gzip.open(PREV/"endpoints_PRIVATE.gz","rb") as f:arch,labels=pickle.load(f)
    assert keys==arch
    np.testing.assert_array_equal(y,labels)
    with np.load(PREV/"batch_PRIVATE.npz") as z:
        for k,v in outer_b.items():np.testing.assert_array_equal(v,z[k])
    pts=lambda rr:{r["pid"] for r in rr}
    assert pts(ra).isdisjoint(pts(dev)|pts(train)) and pts(blind)<=pts(ra)
    assert len(pts(ra))==84 and len({r["target"] for r in ra})==111
    np.savez_compressed(TMP/"outer-A-input_PRIVATE.npz",**outer_a)
    np.savez_compressed(TMP/"outer-B-input_PRIVATE.npz",**outer_b)
    dump("outer-rows_PRIVATE.gz",dict(A=ra,B=blind))
    rb=[r for r in dev if r["task"]=="B" and r["arm"]=="read"]
    bb=[r for r in dev if r["task"]=="B" and r["arm"]=="blind"]
    assert [old.casekey(r) for r in rb]==[old.casekey(r) for r in old.sc.cat("inner_validation","B")[0]]
    ncd=source.PostReportForecaster(PRIV/"NCDSSM-NL-B.pt",.75)
    for split,b,r in (("dev",bb,rb),("outer",blind,read)):
        ref=ncd.reference(b);posterior=ncd.reference_moments(r)
        np.savez_compressed(TMP/f"{split}-B-reference_PRIVATE.npz",blind=ref,read=posterior)
        if split=="outer":
            np.testing.assert_allclose(posterior,np.load(PREV/"ncd_read_PRIVATE.npy"),rtol=0,atol=1e-7)
    ncd_a=FrozenBlindReference(PRIV/"NCDSSM-NL-A.pt")
    np.save(TMP/"outer-A-ncd_PRIVATE.npy",ncd_a(ra))
    print("A/B outer patients",len(pts(ra)),len(pts(blind)),"development A tensors exact",flush=True)
if __name__=="__main__":main()
