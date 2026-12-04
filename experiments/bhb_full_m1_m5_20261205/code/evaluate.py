"""Paired, unretrained baseline replay and five-way patient-level evaluation."""
import csv,json,math,sys
from collections import defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"protocol.json").read_bytes())
OPS=Path("现在的研究工作/DKA血酮预测/研究文档/operations").resolve()
sys.path.insert(0,str(OPS/"bhb_fixed_risk_five_20261204"))
import score_five_tasks as b
ROOT=Path("现在的研究工作/实验结果")
OUT=ROOT/C["run"];TMP=Path("tmp")/C["run"]
MODES=[*C["models"],"long_teacher","ensemble_teacher","short_fixed_axis"]
PRIMARY="long"
CURVES={};POL={};SEED=[];RATES=[];STRATA=[]
def load(path):
    with path.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def save(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def collect(dest,split,metric,dists,points):
    dest[metric]=(dict(dists),list(points))
def add(split,name,metric,values,mat):
    values=np.stack(values)
    val=mat@values.mean(0)
    assert np.isfinite(val).all()
    CURVES[split,metric,name]=val
    for seed,v in zip(b.SEEDS,values@mat[0],strict=True):
        SEED.append(dict(split=split,model=name,metric=metric,seed=seed,score=v))
def readz(path):
    with np.load(path) as z:return dict(z)


def expected_norm(mean,cov):
    eig,vec=np.linalg.eigh(cov)
    assert eig.min()>0
    z=np.einsum("nji,nj->ni",vec,mean)**2
    u=b.old.frozen.u2
    den=1+2*u[None,:,None]*eig[:,None,:]
    log=-.5*np.log(den).sum(-1)-u*(z[:,None,:]/den).sum(-1)
    return -np.expm1(log)@b.old.frozen.quad


def joint_score(z,y,panel):
    if z["L"].ndim==3:return b.joint_score(z,y,panel)
    w,m,c=b.old.joint_arrays(*(z[k] for k in ("pi","xm","L","m","beta","sd")))
    scale=np.array([1.,1.,1.,1./b.SD[1]])
    m=m*scale;c=c*scale[:,None]*scale
    obs=np.column_stack([panel,np.log(y)])*scale
    i,j=np.tril_indices(w.shape[1]);mul=1+(i!=j).astype(int)
    out=[]
    for ww,mm,cc,yy in zip(w,m,c,obs):
        first=ww@expected_norm(mm-yy,cc)
        factor=ww[i]*ww[j]*mul
        second=0.
        for ix in range(0,len(i),256):
            sl=slice(ix,ix+256);a,bb=i[sl],j[sl]
            second+=factor[sl]@expected_norm(mm[a]-mm[bb],cc[a]+cc[bb])
        out.append(first-.5*second)
    return np.array(out)


def verify_mixture(z,y,panel):
    from scipy.special import logsumexp
    n=3
    w,x,L,m,beta,sd=(z[k][:n] for k in ("pi","xm","L","m","beta","sd"))
    whitened=np.linalg.solve(L,(panel[:n,None,:]-x)[...,None])[...,0]
    ll=np.log(w)-.5*(whitened**2).sum(-1)-np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)
    prob=np.exp(ll-logsumexp(ll,axis=1,keepdims=True))
    np.testing.assert_allclose(prob,z["read_w"][:n],rtol=3e-6,atol=4e-8)
    np.testing.assert_allclose(m+(beta*whitened).sum(-1),z["read_m"][:n],rtol=3e-6,atol=4e-7)
    np.testing.assert_allclose(sd,z["read_s"][:n],rtol=3e-6,atol=4e-8)
    small={k:z[k][:1,:4] for k in ("pi","xm","L","m","beta","sd")}
    shared={**small,**{k:small[k][:,0] for k in ("L","beta","sd")}}
    np.testing.assert_allclose(joint_score(small,y[:1],panel[:1]),b.joint_score(shared,y[:1],panel[:1]),rtol=1e-10,atol=1e-9)


def selectors(split,selected,policy,trainpolicy,gains,mat,extra,name,show_external):
    train_keys,_=b.sc.cat("train","B")
    tm=np.array([r["mode"]=="natural" for r in train_keys])
    original=b.old.npz
    def modify(path):
        z=original(path)
        if path.name.endswith("-policy_PRIVATE.npz") and trainpolicy is not None:
            seed=int(path.name.split("-")[0])
            z["train_main"][tm]=trainpolicy[b.SEEDS.index(seed)]
        return z
    for fixed in (False,True):
        metric="B3_50" if fixed else "B3"
        dest={}
        with patch.object(b.old,"npz",modify),patch.object(b,"summarize",partial(collect,dest)):
            rates=b.policy(split,selected,policy,gains,mat,extra,fixed_budget=fixed)
        dist,point=dest[metric]
        for rule,v in dist.items():
            POL[split,metric,name,name if rule==b.CAND else rule]=v
        CURVES[split,metric,name]=dist[b.CAND]
        for seed,v in zip(b.SEEDS,point):
            SEED.append(dict(split=split,model=name,metric=metric,seed=seed,score=v))
        for r in rates:
            RATES.append(dict(split=split,backend=name,metric=metric,rule=name if r["rule"]==b.CAND else r["rule"],rate=r["read_rate"]))
        if show_external:
            for model,v in dist.items():
                if model!=b.CAND:CURVES[split,metric,model]=v


def run(split,task,extra):
    old={}
    with patch.object(b,"summarize",partial(collect,old)):
        b.run(split,task,extra)
    if split=="dev":
        keys,ar=b.sc.cat("inner_validation",task);y,panel=ar["y"],ar["panel"]
    else:
        keys=b.outer_rows()[task];y=np.array([r["y"] for r in keys])
        panel=readz(b.TMP/f"outer-{task}-input_PRIVATE.npz")["panel"].astype(float)
    mask=np.array([r["mode"]!="keep" if task=="A" else r["mode"]=="natural" for r in keys])
    selected=[r for r,k in zip(keys,mask) if k];mat=b.weight_matrix(selected)
    for metric,(dists,_) in old.items():
        for model,v in dists.items():
            if metric=="B3" and model!=b.CAND:continue
            if model==b.CAND:model="archived risk head" if metric=="B4" else "selective"
            elif model=="original selective":model="selective"
            CURVES[split,metric,model]=v
    if task=="A":
        v=[];by=defaultdict(list)
        for seed in b.SEEDS:
            z=readz(TMP/f"{seed}-M1-{split}_PRIVATE.npz")
            law=tuple(z[k] for k in "wms")
            score=b.sc.score_dist((law[0]/law[0].sum(1,keepdims=True),*law[1:]),y)
            v.append(score["crps"][mask])
            oldz=readz(b.TMP/f"{seed}-{split}-A_PRIVATE.npz")
            ref=b.old.dist(oldz,"blind",y)
            for name,row in (("M1",score),("retained",ref)):
                for metric in ("crps","coverage90","width90"):
                    by[name,metric].append(row[metric])
        data=ar if split=="dev" else readz(b.TMP/"outer-A-input_PRIVATE.npz")
        draw=data["draw"] if split=="outer" else readz(b.old.RUN/"inner_validation-A-meta_PRIVATE.npz")["draw"]
        draws=np.array([len(np.unique(g[ch[:,1]>0])) for g,ch in zip(draw,data["x"])])
        natural=np.array([r["mode"]=="natural" for r in keys])
        groups={"all":mask,"natural":mask&natural,"masked":mask&~natural,"0 draws":mask&(draws==0),
                "1 draw":mask&(draws==1),"2 draws":mask&(draws==2),"3+ draws":mask&(draws>=3)}
        for group,ix in groups.items():
            if not ix.any():continue
            subgroup=[r for r,ok in zip(keys,ix) if ok];weights=b.weight_matrix(subgroup)
            for (model,metric),vv in by.items():
                vsub=weights@np.mean(vv,axis=0)[ix]
                STRATA.append(dict(split=split,group=group,model=model,metric=metric,patients=len({r["pid"] for r in subgroup}),rows=int(ix.sum()),**interval(vsub)))
        for mode in MODES:
            if mode=="retained_relabel":CURVES[split,"B1",mode]=CURVES[split,"B1","selective"]
            else:add(split,mode,"B1",v,mat)
        CURVES[split,"B1","retained"]=CURVES[split,"B1","selective"]
        return
    oldpolicy=[readz(b.TMP/f"{s}-{split}-B_PRIVATE.npz")["policy"][mask] for s in b.SEEDS]
    for mode in MODES:
        values=defaultdict(list);sel=[];tr=[]
        for seed in b.SEEDS:
            z=readz(TMP/f"{seed}-{mode}-{split}_PRIVATE.npz")
            if mode=="ensemble_teacher":verify_mixture(z,y,panel)
            blind=b.old.dist(z,"blind",y);post=b.old.dist(z,"read",y)
            for metric,v in (("read_crps",post["crps"]),("B2",blind["crps"]-post["crps"]),
                             ("B4",post["brier"]),("B5",joint_score(z,y,panel)),
                             ("MAE",post["mae"]),("coverage90",post["coverage90"]),("width90",post["width90"])):
                values[metric].append(v[mask])
            sel.append(z["policy"][mask]);tr.append(z["train_policy"])
        for m,v in values.items():add(split,mode,m,v,mat)
        selectors(split,selected,sel,tr,values["B2"],mat,extra,mode,mode==PRIMARY)
        if mode==PRIMARY:
            selectors(split,selected,oldpolicy,None,values["B2"],mat,extra,"old_selector_on_long",False)
        if mode=="retained_relabel":
            for m in values:CURVES[split,m,"retained"]=CURVES[split,m,mode]
            selectors(split,selected,oldpolicy,None,values["B2"],mat,extra,"retained",False)
        print("scored",split,mode,flush=True)


def interval(v):
    lo,hi=np.quantile(v[1:],[.025,.975])
    return dict(score=v[0],lo=lo,hi=hi)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    for sp in ("dev","outer"):
        for task in "AB":run(sp,task,extra)
    prior=load(ROOT/"bhb_innovation_five_20261204/scores.csv")
    err=[]
    for r in prior:
        if r["model"]=="retained report branch":
            err.append(abs(CURVES[r["split"],r["metric"],"retained"][0]-float(r["score"])))
    assert len(err)==12 and max(err)<4e-7,err
    rr=[];paired=[]
    for (sp,metric,model),v in CURVES.items():
        rr.append(dict(split=sp,metric=metric,model=model,**interval(v)))
        for candidate in ("long","retained_relabel","long_teacher","ensemble_teacher","short"):
            if model==candidate or (sp,metric,candidate) not in CURVES:continue
            if metric in ("coverage90","width90"):continue
            direction=1 if metric in ("B2","B3","B3_50") else -1
            control=POL.get((sp,metric,candidate,model),v)
            delta=direction*(CURVES[sp,metric,candidate]-control)
            paired.append(dict(split=sp,metric=metric,candidate=candidate,control=model,**interval(delta)))
    save(OUT/"scores.csv",rr);save(OUT/"paired.csv",paired);save(OUT/"seeds.csv",SEED)
    save(OUT/"read_rates.csv",RATES);save(OUT/"cohorts.csv",b.COUNTS)
    save(OUT/"selectors.csv",[dict(split=sp,metric=m,backend=k,selector=s,**interval(v)) for (sp,m,k,s),v in POL.items()])
    save(OUT/"blind_strata.csv",STRATA)
    logs=[json.loads((TMP/f"{s}-done.json").read_bytes()) for s in b.SEEDS]
    elogs=[json.loads((TMP/f"{s}-ensemble-done.json").read_bytes()) for s in b.SEEDS]
    axis=[json.loads((TMP/f"{s}-axis-done.json").read_bytes()) for s in b.SEEDS]
    (OUT/"runtime.json").write_text(json.dumps(dict(seeds=logs,ensembles=elogs,axis=axis,replay_max_error=max(err)),indent=2),"utf8")
if __name__=="__main__":main()
