"""Patient-matched five-benchmark comparison for the frozen module and individual controls."""
import csv
from collections import defaultdict
import gzip
import pickle
import numpy as np
import torch
from scipy.special import ndtr
from prepare_inputs import TMP,HERE,LARGE,PRIV,old,outer_rows,Path,json

sc=old.sc
OUT=Path("现在的研究工作/实验结果")/HERE.name
PROD=Path("tmp/bhb_circuits_eddi_20261204/products")
CAND="selective + risk readout"
HIGHER={"B2","B3","B3_50"}
SEEDS=old.SEEDS
NORM=json.loads((LARGE/"cohort.json").read_bytes())
SD=np.array(NORM["norm_sd"])
SUMMARY=[];PAIRS=[];SEED_ROWS=[];COUNTS=[]
INTERNAL={"s1","s2","s3","s4","s5","compact-D4-pre","original selective","original D4"}


def read(path):
    with gzip.open(path,"rb") as f:return pickle.load(f)


def save(name,rows):
    with (OUT/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def weight_matrix(keys):
    p,idx=np.unique([r["pid"] for r in keys],return_inverse=True)
    n=len(p)
    draws=np.random.default_rng(20261204).integers(n,size=(4000,n))
    counts=np.vstack([np.ones(n),[np.bincount(row,minlength=n) for row in draws]])
    mat=counts[:,idx]*sc.patient_weights(keys)[None,:]/n
    np.testing.assert_allclose(mat.sum(1),1.)
    return mat


def summarize(split,bench,results,seed_points):
    cand=results[CAND]
    for model,v in results.items():
        assert v.shape==(4001,) and np.isfinite(v).all()
        lo,hi=np.quantile(v[1:],[.025,.975])
        SUMMARY.append(dict(split=split,bench=bench,model=model,score=v[0],lo=lo,hi=hi))
        if model!=CAND:
            delta=(cand-v) if bench in HIGHER else (v-cand)
            lo,hi=np.quantile(delta[1:],[.025,.975])
            PAIRS.append(dict(split=split,bench=bench,control=model,improvement=delta[0],lo=lo,hi=hi))
    for seed,v in zip(SEEDS,seed_points,strict=True):SEED_ROWS.append(dict(split=split,bench=bench,seed=seed,score=v))


def gaussian(ref,y):
    return sc.score_dist((np.ones_like(ref[:,:1]),ref[:,:1],ref[:,1:]),y)


def joint_score(z,y,panel):
    l=old.joint_arrays(z["pi"],z["xm"],z["L"][:,None],z["m"],z["beta"][:,None],z["sd"][:,None])
    return old.score_joint(l,y,panel,SD)["energy4"]


def aligned_joint(rows,panel,y,joints):
    means,cov=map(np.asarray,zip(*joints))
    scale=SD[[2,3,4,1]].copy();scale[3]=1
    loc=np.array(NORM["norm_mu"])[[2,3,4,1]].copy();loc[3]=0
    law=np.ones((len(rows),1)),((means-loc)/scale)[:,None],(cov/scale[:,None]/scale[None,:])[:,None]
    return old.score_joint(law,y,panel,SD)["energy4"]


def gpu_scores(z,y,panel,task,ncd):
    a=old.dist(z,"blind",y)
    if task=="A":return dict(B1=a["crps"])
    e=old.dist(z,"read",y)
    np.testing.assert_allclose(z["risk"],.25*e["prob"]+.75*ncd["prob"],atol=1e-12,rtol=0)
    return dict(B2=a["crps"]-e["crps"],B4=(z["risk"]-(y>=3))**2,B5=joint_score(z,y,panel),
                read_crps=e["crps"],selective_brier=e["brier"])


def add_development(models,task,keys,panel,y):
    for name,scored in old.externals(task,keys).items():
        if task=="A":models[name]["B1"]=[scored["crps"]]
        else:
            for b,k in (("B2","gain_crps"),("B4","brier"),("read_crps","crps")):models[name][b]=[scored[k]]
    if task=="B":
        for name,mp in sc.read(old.RUN/"jointbase_PRIVATE.gz").items():
            models[name]["B5"]=[aligned_joint(keys,panel,y,[mp[old.casekey(r)] for r in keys])]
    for seed in SEEDS:
        mp=read(PROD/f"{seed}-{task}-val-score_PRIVATE.gz")
        assert set(mp)==set(map(old.casekey,keys))
        mapping={"B1":"crps"} if task=="A" else {"B2":"gain_crps","B4":"brier","B5":"energy4","read_crps":"crps"}
        for b,k in mapping.items():models["CircuITS"][b].append(np.array([mp[old.casekey(r)][k] for r in keys]))
        z=old.npz(LARGE/f"{seed}-compact-D4-pre-{task}-inner_validation-pred_PRIVATE.npz")
        a,e=[sc.score_dist(law,y) for law in sc.condition(z,panel)]
        if task=="A":models["compact-D4-pre"]["B1"].append(a["crps"])
        else:
            m=models["compact-D4-pre"];m["B2"].append(a["crps"]-e["crps"]);m["B4"].append(e["brier"]);m["read_crps"].append(e["crps"])
            law=old.joint_arrays(np.ones_like(z["ym"])/z["ym"].shape[1],z["xm"],z["L"],z["ym"],z["beta"],z["s"])
            m["B5"].append(old.score_joint(law,y,panel,SD)["energy4"])
        for name,bench in ([("s1","B1")] if task=="A" else [("s2","B2"),("s4","B4"),("s5","B5")]):
            z=old.npz(old.RUN/f"{seed}-{name}--1-{task}_PRIVATE.npz")
            if bench=="B1":v=old.dist(z,"blind",y)["crps"]
            elif bench=="B2":v=old.dist(z,"blind",y)["crps"]-old.dist(z,"read",y)["crps"]
            elif bench=="B4":v=old.dist(z,"read",y)["brier"]
            else:v=joint_score(z,y,panel)
            models[name][bench].append(v)


def report_value(row,gp):
    mean,cov=gp(row);v=cov[3,3];cond=v-cov[3,:3]@np.linalg.solve(cov[:3,:3],cov[:3,3])
    return 2*np.exp(mean[3]+.5*v)*(ndtr(-np.sqrt(cond/2))-ndtr(-np.sqrt(v/2)))


def policy(split,keys,main_predictions,gains,weights,extra,fixed_budget=False):
    train,dev,*_=sc.read(PRIV/"cases_PRIVATE.pgz")
    tr=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    va=[r for r in dev if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if split=="dev" else outer_rows()["B"]
    assert list(map(old.casekey,va))==list(map(old.casekey,keys))
    tk,_=sc.cat("train","B");tm=np.array([r["mode"]=="natural" for r in tk])
    assert list(map(old.casekey,tr))==[old.casekey(r) for r in tk if r["mode"]=="natural"]
    wt=sc.patient_weights(tr);wt/=wt.sum()
    gp=old.gp_joint(torch.load(PRIV/"MTGP-B.pt",map_location="cpu",weights_only=True))
    gpt,gpv=[np.array([report_value(r,gp) for r in rr]) for rr in (tr,va)]
    allscores=defaultdict(list)
    rates=defaultdict(list)
    for i,seed in enumerate(SEEDS):
        q=old.npz(old.RUN/f"{seed}-policy_PRIVATE.npz")
        with np.load(PROD/f"{seed}-EDDI_PRIVATE.npz") as ed:
            def align(role,rows):
                m=dict(zip(map(tuple,ed[role+"_keys"]),ed[role]))
                return np.array([m[old.casekey(r)] for r in rows])
            et=align("train",tr);ev=align("val",va) if split=="dev" else extra["EDDI",seed]
        models={CAND:(q["train_main"][tm],main_predictions[i]),"MTGP":(gpt,gpv),"EDDI":(et,ev),
                "random":(None,None)}
        if split=="dev":
            vk,_=sc.cat("inner_validation","B");vm=np.array([r["mode"]=="natural" for r in vk])
            models["s3"]=(q["train_s3"][tm],q["val_s3"][vm])
            models["internal_value"]=(q["train_internal"][tm],q["val_internal"][vm])
            maps=[sc.read(PROD/f"{seed}-B-{role}-score_PRIVATE.gz") for role in ("train","val")]
            models["CircuITS"]=[np.array([mp[old.casekey(r)]["value"] for r in rs]) for mp,rs in zip(maps,(tr,va))]
        else:
            models["s3"]=(q["train_s3"][tm],old.npz(TMP/f"{seed}-s3-outer_PRIVATE.npz")["policy"])
            train_circuit=sc.read(PROD/f"{seed}-B-train-score_PRIVATE.gz")
            models["CircuITS"]=(np.array([train_circuit[old.casekey(r)]["value"] for r in tr]),extra["CircuITS","B",seed]["value"])
        models["short_horizon"]=[-np.array([r["t"]-r["c"] for r in rs]) for rs in (tr,va)]
        for name,(train,pred) in models.items():
            if fixed_budget and name!="random":
                levels,inv=np.unique(-pred,return_inverse=True)
                mass=weights@np.eye(len(levels))[inv]
                before=mass.cumsum(axis=1)-mass
                fraction=np.clip((.5-before)/np.maximum(mass,1e-15),0,1)
                used=weights*fraction[:,inv]
                rate=used.sum(axis=1)
                np.testing.assert_allclose(rate,.5,atol=1e-12)
                dv=gains[i]
                allscores[name].append(used@dv-rate*(weights@dv));rates[name].append(rate[0])
                continue
            if name=="random":
                use=np.full(len(keys),.5)
            else:
                ix=np.argsort(train,kind="stable");th=train[ix[min(np.searchsorted(wt[ix].cumsum(),.5),len(ix)-1)]]
                use=(pred>=th if name=="short_horizon" else pred>th).astype(float)
            rate=weights@use;dv=gains[i]
            over=weights@(use*dv)-rate*(weights@dv)
            allscores[name].append(over);rates[name].append(rate[0])
    summarize(split,"B3_50" if fixed_budget else "B3",{m:np.mean(v,axis=0) for m,v in allscores.items()},[v[0] for v in allscores[CAND]])
    return [dict(split=split,rule=m,read_rate=np.mean(v)) for m,v in rates.items()]


def run(split,task,extra):
    if split=="dev":
        keys,data=sc.cat("inner_validation",task);y=data["y"];panel=data["panel"]
    else:
        keys=outer_rows()[task];y=np.array([r["y"] for r in keys])
        with np.load(TMP/f"outer-{task}-input_PRIVATE.npz") as f:panel=f["panel"].astype(float)
    mask=np.array([r["mode"]!="keep" if task=="A" else r["mode"]=="natural" for r in keys])
    rows=[r for r,keep in zip(keys,mask) if keep]
    w=weight_matrix(rows)
    COUNTS.append(dict(split=split,task=task,patients=len({r["pid"] for r in rows}),targets=len({r["target"] for r in rows}),
                       windows=len({(r["pid"],r["win"]) for r in rows}),window_targets=len(rows),
                       high_targets=len({r["target"] for r in rows if r["y"]>=3})))
    models=defaultdict(lambda:defaultdict(list));pred=[]
    if task=="B":
        with np.load(TMP/f"{split}-B-reference_PRIVATE.npz") as f:
            ncd=gaussian(f["read"],y);ncd_blind=gaussian(f["blind"],y)
    for seed in SEEDS:
        z=old.npz(TMP/f"{seed}-{split}-{task}_PRIVATE.npz")
        vals=gpu_scores(z,y,panel,task,ncd if task=="B" else None)
        for b,v in vals.items():
            if b=="selective_brier":
                models["original selective"]["B4"].append(v)
            else:models[CAND][b].append(v)
        if task=="B":pred.append(z["policy"][mask])
    if split=="dev":
        add_development(models,task,keys,panel,y)
    else:
        if task=="A":
            models["NCDSSM-NL"]["B1"]=[gaussian(np.load(TMP/"outer-A-ncd_PRIVATE.npy"),y)["crps"]]
        else:
            m=models["NCDSSM-NL"];m["B2"]=[ncd_blind["crps"]-ncd["crps"]];m["B4"]=[ncd["brier"]];m["read_crps"]=[ncd["crps"]]
            for name,joints in old.build(keys).items():
                models[name]["B5"]=[aligned_joint(keys,panel,y,joints)]
        for name in ("GRU-D","MTGP","GraFITi","CircuITS"):
            add=[extra[name,task,i] for i in SEEDS] if name=="CircuITS" else [extra[name,task]]
            for score in add:
                for b,v in score.items():
                    if b!="value":models[name][b].append(v)
        with np.load(TMP/"health-means_PRIVATE.npz") as f:
            cal=sc.read(Path("tmp/bhb_five_supp_20261204")/f"HealthArc-{task}-restored_PRIVATE.gz")
            residual,ww=cal["residual"],cal["weight"]
            def health_score(means):
                samples=np.exp(means[:,None]+residual)
                return abs(samples-y[:,None])@ww-samples@(ww*(2*ww.cumsum()-ww-1)),((samples>=3)@ww-(y>=3))**2
            hc=health_score(f[task])[0]
            if task=="A":models["HealthArc"]["B1"]=[hc]
            else:
                rc,bs=health_score(f["read"])
                models["HealthArc"].update(B2=[hc-rc],B4=[bs],read_crps=[rc])
        for seed in SEEDS:
            for m,b in ([("s1","B1")] if task=="A" else [("s2","B2"),("s4","B4"),("s5","B5")]):
                z=old.npz(TMP/f"{seed}-{m}-outer_PRIVATE.npz")
                if b=="B1":v=old.dist(z,"blind",y)["crps"]
                elif b=="B2":v=old.dist(z,"blind",y)["crps"]-old.dist(z,"read",y)["crps"]
                elif b=="B4":v=old.dist(z,"read",y)["brier"]
                else:v=joint_score(z,y,panel)
                models[m][b].append(v)
    for b,values in models[CAND].items():
        curves={m:w@np.mean(np.asarray(mp[b])[:,mask],axis=0) for m,mp in models.items() if b in mp}
        summarize(split,b,curves,[w[0]@v[mask] for v in values])
    if task=="B":
        return policy(split,rows,pred,[a[mask] for a in models[CAND]["B2"]],w,extra)
    return []


def main():
    OUT.mkdir(exist_ok=True,parents=True);torch.set_num_threads(1)
    extra=read(TMP/"outer-extra_PRIVATE.gz");rates=[]
    for split in ("dev","outer"):
        for task in "AB":
            rates.extend(run(split,task,extra));print("scored",split,task,flush=True)
    for n,rows in (("同人模型评分",SUMMARY),("患者配对差",PAIRS),("逐种子主评分",SEED_ROWS),("选报告读取率",rates),("队列",COUNTS)):
        save(n,rows)
if __name__=="__main__":main()
