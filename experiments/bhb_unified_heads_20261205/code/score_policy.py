"""Same frozen baseline selectors and budgets as the archived evaluation."""
from collections import defaultdict
import numpy as np
import torch
from score_sources import b,old
nfile=old.nfile
def policy_scores(sp,keys,W,extra,on_dev,trrows,old_b,splitmask,loadmode):
    gains=[];before=[];rules=defaultdict(list)
    def choose(name,train,test):
        rules[name].append((np.asarray(train),np.asarray(test)))
    tm=np.array([r["mode"]=="natural" for r in b.sc.cat("train","B")[0]])
    wt=b.sc.patient_weights(trrows);wt=wt/wt.sum()
    gt=b.old.gp_joint(torch.load(b.PRIV/"MTGP-B.pt",map_location="cpu",weights_only=True))
    gp_train,gp_val=[np.array([b.report_value(r,gt) for r in rs]) for rs in (trrows,on_dev)]
    y=np.array([r["y"] for r in keys])
    for seed in b.SEEDS:
        z=loadmode(seed)
        a=z["blind"][splitmask]
        post=z["read"][splitmask];before.append(a);gains.append(a-post)
        choose("backend",z["train_policy"],z["policy"][splitmask])
        ss=nfile("s3",seed,sp)
        choose("new_s3",ss["train_policy"],ss["policy"][splitmask])
        old=b.old.npz(b.old.RUN/f"{seed}-policy_PRIVATE.npz")
        oldsp=old["val_s3"][splitmask] if sp=="dev" else b.old.npz(b.TMP/f"{seed}-s3-outer_PRIVATE.npz")["policy"][splitmask]
        choose("s3",old["train_s3"][tm],oldsp)
        ctrain=b.read(b.PROD/f"{seed}-B-train-score_PRIVATE.gz")
        cval=b.read(b.PROD/f"{seed}-B-val-score_PRIVATE.gz") if sp=="dev" else None
        choose("CircuITS",[ctrain[b.old.casekey(r)]["value"] for r in trrows],
               [cval[b.old.casekey(r)]["value"] for r in on_dev] if sp=="dev" else extra["CircuITS","B",seed]["value"])
        with np.load(b.PROD/f"{seed}-EDDI_PRIVATE.npz") as ed:
            def align(role,rows):
                look=dict(zip(map(tuple,ed[role+"_keys"]),ed[role]))
                return [look[b.old.casekey(r)] for r in rows]
            choose("EDDI",align("train",trrows),align("val",on_dev) if sp=="dev" else extra["EDDI",seed])
        choose("MTGP",gp_train,gp_val)
        choose("random",np.zeros(len(wt)),np.zeros(len(y)))
    out={}
    for name,blocks in rules.items():
        row=defaultdict(list)
        for (tr,va),dv,blind in zip(blocks,gains,before):
            order=np.argsort(tr,kind="stable");cut=tr[order[min(len(tr)-1,np.searchsorted(wt[order].cumsum(),.5))]]
            use=np.full(len(va),.5) if name=="random" else va>cut
            rate=W@use
            row["rate"].append(rate)
            row["B3"].append(W@(use*dv)-rate*(W@dv))
            _,inv=np.unique(-va,return_inverse=True)
            mass=W@np.eye(inv.max()+1)[inv];prev=mass.cumsum(1)-mass
            for f in (0,.25,.5,.75,1):
                applied=W*np.clip((f-prev)/np.maximum(mass,1e-15),0,1)[:,inv]
                np.testing.assert_allclose(applied.sum(1),f,atol=1e-12)
                row[f].append(W@blind-applied@dv)
                if f==.5:row["B3_50"].append(applied@dv-f*(W@dv))
        curves={k:np.mean(v,axis=0) for k,v in row.items()}
        curves["AUIC"]=.25*(curves[0]/2+curves[.25]+curves[.5]+curves[.75]+curves[1]/2)
        out[name]=(curves,row)
    return out
