"""Patient-paired replay of one residual branch at a time on the exact frozen parent."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_six_revision_20261205"))
spec=importlib.util.spec_from_file_location("six_revision_metrics",HERE.parent/"bhb_six_revision_20261205"/"score.py")
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
b,case_data,ep=previous.b,previous.case_data,previous.ep

TMP=Path("tmp")/HERE.name
OUT=ep.ROOT/HERE.name
ALL=[];PAIRS=[];BY_SEED=[]


def save(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def policy(score,train,weights,W,gains):
    ix=np.argsort(train,kind="stable")
    cut=train[ix[min(np.searchsorted(weights[ix].cumsum(),.5),len(ix)-1)]]
    use=score>cut
    rate=W@use
    _,inv=np.unique(-score,return_inverse=True)
    mass=W@np.eye(inv.max()+1)[inv];prior=mass.cumsum(1)-mass
    used=W*np.clip((.5-prior)/np.maximum(mass,1e-15),0,1)[:,inv]
    np.testing.assert_allclose(used.sum(1),.5,atol=1e-12)
    return {"B3":W@(use*gains)-rate*(W@gains),"B3_50":used@gains-.5*(W@gains),"read_rate":rate}


def continuous(fields,y,mask):
    w,m,s=[fields[k][mask] for k in "wms"]
    return b.sc.score_dist((w/w.sum(1,keepdims=True),m,s),y)


def run(sp,weights,gold):
    _,_,A,ya,WA=case_data(sp,"A")
    _,data,B,y,W=case_data(sp,"B")
    panel=data["panel"][B].astype(float)
    store={}
    for seed in b.SEEDS:
        az=previous.nfile("mainA",seed,sp)
        z=previous.nfile("main",seed,sp)
        parent={k:v[B] for k,v in z.items() if k!="train_policy"}
        pre,post=[b.old.dist(parent,a,y) for a in ("blind","read")]
        for t in range(1,6):
            with np.load(TMP/f"{seed}-S{t}-{sp}_PRIVATE.npz") as f:out=dict(f)
            gate=int(out["gate"])
            if t==1:
                old={"B1":WA@continuous(az,ya,A)["crps"]}
                new={"B1":WA@continuous(out,ya,A)["crps"]}
            if t==2:
                r=continuous(out,y,B)["crps"]
                old={"B2":W@(pre["crps"]-post["crps"]),"read_crps":W@post["crps"]}
                new={"B2":W@(pre["crps"]-r),"read_crps":W@r}
                np.testing.assert_allclose(new["B2"]-old["B2"],old["read_crps"]-new["read_crps"],atol=1e-12)
            if t==3:
                gain=pre["crps"]-post["crps"]
                old=policy(parent["policy"],z["train_policy"],weights,W,gain)
                new=policy(out["policy"][B],out["train_policy"],weights,W,gain)
            if t==4:
                old={"B4":W@post["brier"]}
                new={"B4":W@((out["prob"][B]-(y>=3))**2)}
            if t==5:
                old={"B5":W@b.joint_score(parent,y,panel)}
                new={"B5":W@b.joint_score({k:out[k][B] for k in ("pi","xm","L","m","beta","sd")},y,panel)}
            for k in old:
                for model,v in (("parent",old[k]),("always_on",new[k]),("train_selected",new[k] if gate else old[k])):
                    store.setdefault((t,k,model),[]).append(v)
                    BY_SEED.append(dict(split=sp,task=t,metric=k,mode=model,seed=seed,enabled=gate,value=v[0]))
    means={k:np.mean(v,axis=0) for k,v in store.items()}
    errors=[]
    for (t,k,mode),curve in means.items():
        ALL.append(dict(split=sp,task=t,metric=k,mode=mode,**ep.summary(curve)))
        if mode=="parent" and k!="read_rate":
            err=abs(curve[0]-gold[sp,k]);errors.append(err)
            assert err<2e-7,(sp,k,err)
        if mode!="parent" and k!="read_rate":
            sign=1 if k in ("B2","B3","B3_50") else -1
            diff=(curve-means[t,k,"parent"])*sign
            PAIRS.append(dict(split=sp,task=t,metric=k,mode=mode,**ep.summary(diff)))
    return errors


if __name__=="__main__":
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True,parents=True)
    with (ep.ROOT/"bhb_six_revision_20261205"/"scores.csv").open(encoding="utf-8-sig") as f:
        gold={(r["split"],r["metric"]):float(r["value"]) for r in csv.DictReader(f) if r["model"]=="main"}
    train=[r for r in b.read(b.PRIV/"cases_PRIVATE.pgz")[0] if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    weights=b.sc.patient_weights(train);weights/=weights.sum()
    errors=run("dev",weights,gold)+run("outer",weights,gold)
    save(OUT/"scores.csv",ALL);save(OUT/"paired.csv",PAIRS);save(OUT/"seeds.csv",BY_SEED)
    aud=[json.loads((TMP/f"{seed}-audit.json").read_bytes()) for seed in b.SEEDS]
    (OUT/"verification.json").write_text(json.dumps(dict(parent_scores_checked=len(errors),max_error=max(errors),
                    zero_strength_max_error=max(x["zero_strength_max_error"] for x in aud),runs=aud),indent=2))
    for r in ALL:
        if r["metric"]=="B"+str(r["task"]):print(r["split"],r["metric"],r["mode"],round(r["value"],5))
