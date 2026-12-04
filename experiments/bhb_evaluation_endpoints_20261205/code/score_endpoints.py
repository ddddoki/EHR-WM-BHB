"""Frozen forecast replay. Run in the authorized BHB workspace from the project root."""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logsumexp, logit, roots_legendre

OPS=Path("现在的研究工作/DKA血酮预测/研究文档/operations").resolve()
sys.path.insert(0,str(OPS/"bhb_fixed_risk_five_20261204"))
import score_five_tasks as b
from outer_controls import CircuitLaw, CircuITS, PRODUCT, fit

ORIG="bhb_full_m1_m5_20261205"
ROOT=Path("现在的研究工作/实验结果")
OUT=ROOT/"bhb_evaluation_endpoints_20261205"
OUT.mkdir(parents=True,exist_ok=True)
TORCH_DEVICE="cuda"
def write(file,rows):
    with (OUT/file).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def empirical(samples,weights,y):
    q=samples[:,np.searchsorted(weights.cumsum(),[.05,.10,.25,.5,.75,.90,.95])]
    # For a fixed ordered residual bank equal tail sets must have bit-identical risks.
    tail_mass=np.r_[weights[::-1].cumsum()[::-1],0.]
    e=np.abs(q[:,3]-y);p=tail_mass[(samples<3).sum(axis=1)]
    wis=.5*e
    for i,alpha in enumerate((.1,.2,.5)):
        l,h=q[:,i],q[:,6-i]
        wis+=.5*alpha*(h-l)+np.maximum(l-y,0)+np.maximum(y-h,0)
    return dict(mae=e,mean_square=(samples@weights-y)**2,wis=wis/3.5,coverage90=((q[:,0]<=y)&(y<=q[:,6])).astype(float),
                width90=q[:,6]-q[:,0],crps=abs(samples-y[:,None])@weights-samples@(weights*(2*weights.cumsum()-weights-1)),
                prob=p,brier=(p-(y>=3))**2)

def gaussian_joint(w,m,C,target,jac):
    """Physical-axis nats per coordinate with Jacobian in raw BHB and electrolyte units."""
    d=target[:,None]-m
    L=np.linalg.cholesky(C)
    z=np.linalg.solve(L,d[...,None])[...,0]
    l=-.5*(z*z).sum(-1)-np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)-2*np.log(2*np.pi)
    var=np.diagonal(C,axis1=-2,axis2=-1)
    marg=-.5*(d*d/var+np.log(2*np.pi*var))
    return dict(njNLL=(-logsumexp(np.log(w)+l,axis=1)+jac)/4,
                mNLL=(-logsumexp(np.log(w)[...,None]+marg,axis=1).sum(-1)+jac)/4)

@torch.no_grad()
def circuit_params(rows,seed):
    ck=torch.load(PRODUCT/f"{seed}-B-weights_PRIVATE.pt",map_location="cpu",weights_only=True)
    mu,sd=map(np.array,(ck["mu"],ck["sd"]))
    model=CircuITS(5,32,2,dict(context_dim=32,mlp_layers=2,mlp_dim=32,flow_layers=1,flow_hid_dim=8),device=TORCH_DEVICE,components=2).cuda()
    model.activate_copula();model.load_state_dict(ck["state"]);model.eval()
    seq=fit.encode([dict(r,y=1.,px=(0.,0.,0.)) for r in rows],mu,sd,"B")
    for k in range(0,len(rows),32):
        ids=list(range(k,min(k+32,len(rows))))
        x,m,q,mq,_=fit.batch(seq,ids,TORCH_DEVICE)
        ctx,sw,fw=model.encoder(x,m,q,mq)
        params=model.DSF.marginal_conditioner(torch.stack(ctx.chunk(2,dim=-1),2)).cpu().numpy()
        logs=[]
        for state in itertools.product(range(2),repeat=4):
            leaf=torch.zeros(len(ids),2,5,device=TORCH_DEVICE)
            for j,c in enumerate(state):leaf[:,1-c,j+1]=-1e6
            logs.append(model.circuit(leaf,sw,fw))
        for param,w in zip(params,torch.stack(logs,-1).exp().cpu().numpy()):
            yield CircuitLaw(param,w,mu,sd)

def circuit_score(law,row):
    y=row["y"];panel=(np.asarray(row["px"])-law.mu[2:])/law.sd[2:]
    post=law.posterior(panel);scores=law.marginal(y,post)
    # Logistic mixture on the inverse-softplus scale. Integrate its physical mean.
    means=[]
    for n in (128,256):
        u,gw=roots_legendre(n)
        z=(logit((u[:,None,None]+1)/2)-law.b[0])/law.a[0]
        m=np.einsum("t,tck,ck->c",gw/2,np.logaddexp(0,law.mu[1]+law.sd[1]*z),law.w[0])
        means.append(m@np.array([1-post,post]))
    np.testing.assert_allclose(*means,rtol=3e-4,atol=3e-4)
    scores["mean_square"]=(means[-1]-y)**2
    x=np.r_[law.standardized(y),panel][:,None,None];h=law.a*x+law.b
    ld=logsumexp(np.log(law.w)+np.log(law.a)-np.logaddexp(0,h)-np.logaddexp(0,-h),axis=-1)
    # Convert each univariate density back to the common physical coordinate system.
    ld-=np.log(law.sd[[1,2,3,4]])[:,None];ld[0]-=np.log(-np.expm1(-y))
    states=law.states;logw=np.log(law.pi)
    leaves=ld[np.arange(4),states]
    scores["njNLL"]=-logsumexp(logw+leaves.sum(1))/4
    scores["mNLL"]=-logsumexp(logw[:,None]+leaves,axis=0).mean()
    return scores

def rank_scores(p,event,W):
    # Group tied probabilities before forming ROC trapezoids and stepwise precision-recall.
    ix=np.argsort(-p,kind="stable");end=np.r_[np.diff(p[ix])!=0,True]
    tp=np.cumsum(W[:,ix]*event[ix],axis=1)[:,end];fp=np.cumsum(W[:,ix]*(1-event[ix]),axis=1)[:,end]
    pos=tp[:,-1];neg=fp[:,-1]
    area=(np.diff(tp,axis=1,prepend=0)*(fp[:,-1:]-fp+.5*np.diff(fp,axis=1,prepend=0))).sum(1)
    ap=(np.diff(tp,axis=1,prepend=0)*np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)).sum(1)
    return {"AUROC":np.divide(area,pos*neg,out=np.full_like(pos,np.nan),where=(pos*neg)>0),
            "AP":np.divide(ap,pos,out=np.full_like(pos,np.nan),where=pos>0)}

def aggregate(a,W,y,scale):
    result={k: W@a[k] for k in ("crps","mae","mean_square","wis","coverage90","width90","brier","njNLL","mNLL","raw_MAE","raw_MSE") if k in a}
    result["sMAE"]=result["mae"]/scale
    if "raw_MAE" in result:result["raw_sMAE"]=result["raw_MAE"]/scale
    result.update(rank_scores(a["prob"],(y>=3).astype(float),W))
    return result

def assemble(split,train,dev):
    archived=b.sc.cat("inner_validation","B")[0] if split=="dev" else b.outer_rows()["B"]
    natural=np.array([r["mode"]=="natural" for r in archived])
    source={b.old.casekey(r):r for r in dev if r["task"]=="B" and r["arm"]=="blind"} if split=="dev" else {b.old.casekey(r):r for r in archived}
    rows=[source[b.old.casekey(r)] for r,ok in zip(archived,natural) if ok]
    y=np.array([r["y"] for r in rows]);panel=np.array([r["px"] for r in rows])
    W=b.weight_matrix(rows);weights=b.sc.patient_weights(train);weights/=weights.sum()
    yt=np.array([r["y"] for r in train]);scale=np.sqrt(weights@(yt-weights@yt)**2)
    order=np.argsort(yt);pop=empirical(np.broadcast_to(yt[order],(len(y),len(yt))),weights[order],y)
    ans={"Training marginal":[aggregate(pop,W,y,scale)]}
    null=ans["Training marginal"][0]
    np.testing.assert_allclose(null["AUROC"][np.isfinite(null["AUROC"])],.5,atol=1e-12)
    ok=np.isfinite(null["AP"])
    np.testing.assert_allclose(null["AP"][ok],(W@(y>=3))[ok],atol=1e-12)
    def add(model,a):ans.setdefault(model,[]).append(aggregate(a,W,y,scale))
    fixed=b.TMP
    for mode in ("long","retained_relabel"):
        for seed in b.SEEDS:
            z=b.old.npz(Path("tmp")/ORIG/f"{seed}-{mode}-{split}_PRIVATE.npz")
            z={k:v[natural] for k,v in z.items() if k!="train_policy"}
            a=b.old.dist(z,"read",y)
            if mode=="long":
                law=b.old.joint_arrays(z["pi"],z["xm"],z["L"][:,None],z["m"],z["beta"][:,None],z["sd"][:,None])
                pp=(panel-np.array(b.NORM["norm_mu"])[2:])/b.SD[2:]
                a.update(gaussian_joint(*law,np.column_stack((pp,np.log(y))),np.log(y)+np.log(b.SD[2:]).sum()))
            add("long" if mode=="long" else "retained",a)
    readrows=[dict(r,arm="read",seq=r["seq"]+((r["c"],(None,None,*r["px"])),)) for r in rows]
    joint=b.old.build(rows);reference=b.old.npz(fixed/f"{split}-B-reference_PRIVATE.npz")["read"][natural]
    for model in b.sc.v2.BASELINES:
        if model=="NCDSSM-NL":m,s=reference.T
        elif model!="HealthArc":
            ck=torch.load(b.PRIV/f"{model}-B.pt",map_location="cpu",weights_only=True)
            net=b.sc.v2.make(model).cuda().eval();net.load_state_dict(ck["state"])
            m,s=b.sc.v2.evaluate(net,[{k:r[k] for k in ("t","c","seq")} for r in readrows],np.array(ck["mu"]),np.array(ck["sd"]),"cuda").T
        if model in ("GraFITi","HealthArc"):
            cal=b.read(Path("tmp/bhb_five_supp_20261204")/f"{model}-B-restored_PRIVATE.gz")
            if split=="dev":m=np.array([cal["mean"][b.sc.v2.key(r)] for r in readrows])
            elif model=="HealthArc":m=np.load(fixed/"health-means_PRIVATE.npz")["read"][natural]
            a=empirical(np.exp(m[:,None]+cal["residual"]),cal["weight"],y)
            a.update(raw_MAE=abs(np.exp(m)-y),raw_MSE=(np.exp(m)-y)**2)
        else:a=b.gaussian(np.column_stack((m,s)),y)
        if model in joint:
            m,c=map(np.stack,zip(*joint[model]))
            a.update(gaussian_joint(np.ones((len(y),1)),m[:,None],c[:,None],np.column_stack((panel,np.log(y))),np.log(y)))
        add(model,a)
    for seed in b.SEEDS:
        scores=[circuit_score(law,r) for law,r in zip(circuit_params(rows,seed),rows,strict=True)]
        add("CircuITS",{k:np.array([v[k] for v in scores]) for k in scores[0]})
    return {model:{k:np.mean([a[k] for a in byseed],axis=0) for k in byseed[0]} for model,byseed in ans.items()}

def summary(v):
    valid=np.isfinite(v[1:]);lo,hi=np.quantile(v[1:][valid],[.025,.975])
    return dict(value=v[0],lo=lo,hi=hi,valid_draws=int(valid.sum()))

def main():
    torch.set_num_threads(1)
    train,dev,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    prior={(r["split"],r["model"],r["metric"]):float(r["score"]) for r in b.old.readcsv(ROOT/ORIG/"scores.csv")}
    rows=[];pairs=[];err=[]
    for split in ("dev","outer"):
        ans=assemble(split,train,dev);base=ans["Training marginal"]
        for model,s in ans.items():
            s["RMSE"]=np.sqrt(s["mean_square"])
            if model!="Training marginal":
                for k,arch in (("crps","read_crps"),("brier","B4")):
                    d=abs(s[k][0]-prior[split,model,arch]);err.append(d)
                    assert d<2e-4,(split,model,k,d)
            s["CRPSS"]=1-s["crps"]/base["crps"];s["BrierSkill"]=1-s["brier"]/base["brier"]
            for k,v in s.items():rows.append(dict(split=split,model=model,metric=k,**summary(v)))
        for model,s in ans.items():
            if model=="long":continue
            for k in (set(s)&set(ans["long"]))-{"coverage90","width90"}:
                increment=ans["long"][k]-s[k]
                if k not in ("AUROC","AP","CRPSS","BrierSkill"):increment=-increment
                pairs.append(dict(split=split,model=model,metric=k,**summary(increment)))
            for key,target in (("raw_MSE","mean_square"),("raw_MAE","mae"),("raw_sMAE","sMAE")):
                if key in s:
                    pairs.append(dict(split=split,model=model,metric=key,**summary(s[key]-ans["long"][target])))
        print("verified",split,flush=True)
    write("scores.csv",rows);write("paired.csv",sorted(pairs,key=lambda x:(x["split"],x["model"],x["metric"])))
    (OUT/"replay.json").write_text(json.dumps(dict(checked=len(err),max_error=max(err),draws=4000),indent=2),"utf8")
if __name__=="__main__":main()
