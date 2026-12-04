"""New-blueprint endpoints, matched budgets and paired improvements on both reused cohorts."""
import csv
import json
from collections import defaultdict
import pickle
from pathlib import Path

from replay_controls import TMP, b, ep
import numpy as np
import torch

OUT=ep.ROOT/TMP.name
LONG=Path("tmp")/ep.ORIG
HIGH={"B2","B3","B3_50","AP","AUROC","CRPSS","BrierSkill"}
EXTERNAL=("GRU-D","MTGP","NCDSSM-NL","GraFITi","HealthArc","CircuITS","EDDI")
META=["B1","B2","B3","B4","B5","read_crps","B3_50"]
POINTS=[]; PAIRS=[]; SEEDS=[]; BUDGET=[]; STRATA=[]; READ_STRATA=[]; CHECK=[]; RATES=[]; PRIMARY=[]


def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def summary(v):
    if not np.isfinite(v[0]):raise ValueError("Undefined point estimate")
    return ep.summary(v)


def nfile(model,seed,sp):
    return b.old.npz(TMP/f"{seed}-{model}-{sp}_PRIVATE.npz")


def case_data(sp,task):
    if sp=="dev":rows,z=b.sc.cat("inner_validation",task)
    else:rows=b.outer_rows()[task];z=b.old.npz(b.TMP/f"outer-{task}-input_PRIVATE.npz")
    mask=np.array([r["mode"]!="keep" if task=="A" else r["mode"]=="natural" for r in rows])
    keys=[r for r,ok in zip(rows,mask) if ok]
    return keys,z,mask,np.array([r["y"] for r in keys]),b.weight_matrix(keys)


def record(values,model,metric,arrays,W,sp):
    curves=np.stack([W@v for v in arrays])
    values[model][metric]=curves.mean(0)
    for seed,s in zip(b.SEEDS,curves):
        SEEDS.append(dict(split=sp,model=model,metric=metric,seed=seed,value=s[0]))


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
        a=b.old.dist(z,"blind",old_b)["crps"][splitmask]
        post=b.old.dist(z,"read",old_b)["crps"][splitmask];before.append(a);gains.append(a-post)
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


def run(sp,train,all_dev,extra,reference):
    with (TMP/f"{sp}-controls_PRIVATE.pkl").open("rb") as f:old,supp=pickle.load(f)
    values=defaultdict(dict)
    for metric,models in old.items():
        if metric.startswith("B3"):continue
        for model,v in models.items():
            if model in EXTERNAL or model in ("s1","s2","s4","s5"):
                values[model][metric]=v
    for model,metrics in supp.items():values[model].update(metrics)
    keys,data,mask,y,W=case_data(sp,"A")
    stats=b.old.npz(b.old.RUN/"inner_validation-A-meta_PRIVATE.npz") if sp=="dev" else data
    draws=np.array([len(np.unique(g[ch[:,1]>0])) for g,ch in zip(stats["draw"][mask],data["x"][mask])])
    for model in ("main","s1_new","long","retained","s1"):
        arrays=[]
        for seed in b.SEEDS:
            if model in ("main","s1_new"):z=nfile("mainA" if model=="main" else "s1",seed,sp)
            elif model=="long":z=b.old.npz(LONG/f"{seed}-M1-{sp}_PRIVATE.npz")
            else:
                path=(b.TMP/f"{seed}-{sp}-A_PRIVATE.npz" if model=="retained" else
                      b.old.RUN/f"{seed}-s1--1-A_PRIVATE.npz" if sp=="dev" else b.TMP/f"{seed}-s1-outer_PRIVATE.npz")
                z={k.removeprefix("blind_"):v for k,v in b.old.npz(path).items() if k.startswith("blind_")}
            w,m,s=(z[k][mask] for k in "wms")
            arrays.append(b.sc.score_dist((w/w.sum(1,keepdims=True),m,s),y))
        record(values,model,"B1",[a["crps"] for a in arrays],W,sp)
        if model=="long":values["orth"]["B1"]=values["long"]["B1"]
        natural=np.array([r["mode"]=="natural" for r in keys])
        for group,sub in (("natural",natural),("masked",~natural),("0 draws",draws==0),("1 draw",draws==1),("2 draws",draws==2),("3+ draws",draws>=3)):
            if not sub.any():continue
            rows=[r for r,ok in zip(keys,sub) if ok];mat=b.weight_matrix(rows)
            for k in ("crps","coverage90","width90"):
                v=mat@np.mean([a[k][sub] for a in arrays],axis=0)
                STRATA.append(dict(split=sp,model=model,stratum=group,patients=len({r["pid"] for r in rows}),metric=k,**summary(v)))
    keys,data,mask,y,W=case_data(sp,"B")
    all_y=b.sc.cat("inner_validation","B")[1]["y"] if sp=="dev" else np.array([r["y"] for r in b.outer_rows()["B"]])
    panel=data["panel"][mask].astype(float)
    keys_set=set(map(b.old.casekey,keys))
    on_dev=[r for r in all_dev if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if sp=="dev" else keys
    assert list(map(b.old.casekey,on_dev))==list(map(b.old.casekey,keys)) and len(keys_set)==len(keys)
    weight=b.sc.patient_weights(train);weight/=weight.sum()
    training_y=np.array([r["y"] for r in train]);scale=np.sqrt(weight@(training_y-weight@training_y)**2)
    for name in ("main","orth","long","retained","s2_new","s4_new","s5_new","s2","s4","s5"):
        current=defaultdict(list);native=[]
        for seed in b.SEEDS:
            if name in ("long","retained"):
                source="long" if name=="long" else "retained_relabel"
                z=b.old.npz(LONG/f"{seed}-{source}-{sp}_PRIVATE.npz")
            elif name in ("s2","s4","s5"):
                path=b.old.RUN/f"{seed}-{name}--1-B_PRIVATE.npz" if sp=="dev" else b.TMP/f"{seed}-{name}-outer_PRIVATE.npz"
                z=b.old.npz(path)
            else:z=nfile(name.removesuffix("_new"),seed,sp)
            z={k:v[mask] for k,v in z.items() if k!="train_policy"}
            if name=="s4_new":
                current["B4"].append((z["prob"]-(y>=3)).astype(float)**2)
                rank=ep.rank_scores(z["prob"],(y>=3).astype(float),W)
                native.append(rank);continue
            a=b.old.dist(z,"blind",y);r=b.old.dist(z,"read",y)
            if name=="s4":
                current["B4"].append(r["brier"])
                native.append(ep.rank_scores(r["prob"],(y>=3).astype(float),W))
                continue
            if name not in ("s5_new","s5"):
                for k,v in (("B2",a["crps"]-r["crps"]),("B_blind_CRPS",a["crps"]),("read_crps",r["crps"])):
                    current[k].append(v)
            if name not in ("s2_new","s2"):
                current["B5"].append(b.joint_score(z,y,panel))
                joint=b.old.joint_arrays(z["pi"],z["xm"],z["L"][:,None],z["m"],z["beta"][:,None],z["sd"][:,None])
                if name!="retained":r.update(ep.gaussian_joint(*joint,np.column_stack((panel,np.log(y))),np.log(y)+np.log(b.SD[2:]).sum()))
            if name in ("main","orth","long","retained"):current["B4"].append(r["brier"])
            native.append(ep.aggregate(r,W,y,scale))
        for k,v in current.items():record(values,name,k,v,W,sp)
        if name in ("main","orth","long","retained","s2","s2_new"):
            hours=(data["q"][mask,0]-data["q"][mask,2])*12
            for group,ix in (("<=2h",hours<=2),("2-6h",(hours>2)&(hours<=6)),(">6h",hours>6)):
                if not ix.any():continue
                sk=[r for r,ok in zip(keys,ix) if ok];wm=b.weight_matrix(sk)
                for k in ("read_crps","B2"):
                    curve=wm@np.mean(current[k],axis=0)[ix]
                    READ_STRATA.append(dict(split=sp,model=name,report_to_target=group,patients=len({r['pid'] for r in sk}),metric=k,**summary(curve)))
        for k in native[0]:
            vv=np.stack([v[k] for v in native]).mean(0)
            values[name][k]=vv
    for name in EXTERNAL:
        if "B2" in values[name] and "read_crps" in values[name]:
            values[name]["B_blind_CRPS"]=values[name]["B2"]+values[name]["read_crps"]
    for back in ("main","long","orth","retained"):
        def load(seed):
            if back in ("main","orth"):return nfile(back,seed,sp)
            source="long" if back=="long" else "retained_relabel"
            z=b.old.npz(LONG/f"{seed}-{source}-{sp}_PRIVATE.npz")
            if back=="retained":
                z["policy"]=b.old.npz(b.TMP/f"{seed}-{sp}-B_PRIVATE.npz")["policy"]
                tm=np.array([r["mode"]=="natural" for r in b.sc.cat("train","B")[0]])
                z["train_policy"]=b.old.npz(b.old.RUN/f"{seed}-policy_PRIVATE.npz")["train_main"][tm]
            return z
        table=policy_scores(sp,keys,W,extra,on_dev,train,all_y,mask,load)
        for rule,(cv,raw) in table.items():
            name=back if rule=="backend" else "s3_new" if rule=="new_s3" else rule
            RATES.append(dict(split=sp,backend=back,selector=name,**summary(cv["rate"])))
            for k in ("B3","B3_50","AUIC",0,.25,.5,.75,1):
                BUDGET.append(dict(split=sp,backend=back,selector=name,metric=(k if isinstance(k,str) else "policy_CRPS"),budget=(k if not isinstance(k,str) else ""),**summary(cv[k])))
            if back=="main" or rule=="backend":
                for k in ("B3","B3_50","AUIC"):values[name][k]=cv[k]
                for seed,curve in zip(b.SEEDS,raw["B3"]):
                    SEEDS.append(dict(split=sp,model=name,metric="B3",seed=seed,value=curve[0]))
    for name,metrics in list(values.items()):
        if "mean_square" in metrics:metrics["RMSE"]=np.sqrt(metrics["mean_square"])
        if "crps" in metrics:metrics["CRPSS"]=1-metrics["crps"]/values["Training marginal"]["crps"]
        if "B4" in metrics:metrics["BrierSkill"]=1-metrics["B4"]/values["Training marginal"]["brier"]
        for k,v in metrics.items():POINTS.append(dict(split=sp,model=name,metric=k,**summary(v)))
    for (split,name,k),val in reference.items():
        if split!=sp or name not in ("long","retained",*EXTERNAL,"s1","s2","s4","s5") or k not in META:continue
        if k.startswith("B3") and name not in ("long","retained"):continue
        if k not in values[name]:raise KeyError((split,name,k))
        diff=abs(values[name][k][0]-val);assert diff<3e-6,(sp,name,k,diff)
        CHECK.append(diff)
    for which,ctrl in [("main",t) for t in ("long","orth","retained",*EXTERNAL,"Training marginal")]+[(f"s{i}_new",t) for i in range(1,6) for t in (f"s{i}","main",*EXTERNAL)]:
        for k in sorted(set(values[which])&set(values[ctrl])):
            if k in ("coverage90","width90"):continue
            diff=values[which][k]-values[ctrl][k]
            if k not in HIGH:diff=-diff
            PAIRS.append(dict(split=sp,model=which,control=ctrl,metric=k,**summary(diff)))
        if which=="main":
            for k,main_key in (("raw_MSE","mean_square"),("raw_MAE","mae"),("raw_sMAE","sMAE")):
                if k in values[ctrl]:PAIRS.append(dict(split=sp,model=which,control=ctrl,metric=k,**summary(values[ctrl][k]-values[which][main_key])))
    contrasts=[]
    for ctrl in ("NCDSSM-NL","MTGP"):
        effect=values[ctrl]["read_crps"]-values["main"]["read_crps"]
        centered=effect[1:]-effect[0]
        p=(1+np.count_nonzero(abs(centered)>=abs(effect[0])))/(1+len(centered))
        contrasts.append((p,ctrl,effect))
    prev=0.
    for rank,(p,ctrl,effect) in enumerate(sorted(contrasts,key=lambda row:row[0])):
        prev=max(prev,min(1.,(2-rank)*p))
        PRIMARY.append(dict(split=sp,control=ctrl,**summary(effect),centered_bootstrap_p_two_sided=p,holm_p=prev))
    print("Scored",sp,"old cells replayed",len(CHECK),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True,parents=True)
    train,dev,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    ref={(r["split"],r["model"],r["metric"]):float(r["score"]) for r in b.old.readcsv(ep.ROOT/ep.ORIG/"scores.csv")}
    for sp in ("dev","outer"):
        run(sp,train,dev,b.read(b.TMP/"outer-extra_PRIVATE.gz"),ref)
    write("scores.csv",POINTS);write("paired.csv",PAIRS);write("budget.csv",BUDGET)
    write("read_rates.csv",RATES);write("seeds.csv",SEEDS);write("blind_strata.csv",STRATA)
    write("report_time_strata.csv",READ_STRATA);write("primary.csv",PRIMARY)
    (OUT/"verification.json").write_text(json.dumps(dict(replayed=len(CHECK),max_error=max(CHECK),patient_bootstraps=4000,
        runs=[json.loads((TMP/f"{s}-done.json").read_bytes()) for s in b.SEEDS]),indent=2))
