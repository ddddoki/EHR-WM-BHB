"""Run nested training, freeze each seed, and score both reused cohorts."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from data import HERE,p,SEED,say,train_data,eval_data,signature
from nets import pretrain,fit_prior
from unified_fit import (take,prepare_b,features,outs,fit_report,fit_policy,policy,value,masked_posterior)
from laws import (td,calibrated,design,params,post_context,post_cdf,scores,prior_u,energy,cdf,pdf,
                  qgrid,invcdf,from_u,interp,gauss,sobol)
os.umask(0o077)
MODES={"bridge":(),"M2":(2,),"M4":(4,),"M5":(5,),"M24":(2,4),"M245":(2,4,5)}
def save(path,obj):
    temporary=path.with_suffix(".part");torch.save(obj,temporary);temporary.replace(path)
def store_np(path,items):
    with path.with_suffix(".part").open("wb") as fp:
        np.savez_compressed(fp,**{k:v.detach().cpu().numpy() for k,v in items.items()})
    path.with_suffix(".part").replace(path)

def fit_system(full,heads,ix,y,w,inner,small,smoke):
    d=take(full,ix);h=copy.deepcopy(heads)
    if small:
        for k in (2,4,5):
            old=h[k].read[-1]
            layer=nn.Linear(224,old.out_features).cuda()
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias);h[k].read=layer
    def rep(ds):
        return {k:ds["emb"][:,0].float() for k in h} if small else features(h,ds)
    hf=rep(d);yi=y[ix];wi=w[ix]
    # M4 on M2 is fitted using M2 forecasts from other patient groups.
    oof=torch.zeros(len(yi),12,device="cuda",dtype=torch.float64)
    for k in range(3):
        tr=inner[ix]!=k;te=~tr
        hi={i:copy.deepcopy(v) if i==2 else v for i,v in h.items()}
        fit_report(take(d,tr),yi[tr],wi[tr],hi,take(hf,tr),2,(2,),smoke)
        with torch.no_grad():oof[te]=hi[2].read(hf[2][te]).double()
    fit_report(d,yi,wi,h,hf,2,(2,),smoke)
    fit_report(d,yi,wi,h,hf,4,(4,),smoke)
    solo=copy.deepcopy(h[4]);h[4]=copy.deepcopy(heads[4])
    if small:
        h[4].read=copy.deepcopy(solo.read)
        nn.init.zeros_(h[4].read.weight);nn.init.zeros_(h[4].read.bias)
    fit_report(d,yi,wi,h,hf,4,(2,4),smoke,upstream=oof)
    fit_report(d,yi,wi,h,hf,5,(5,),smoke)
    return h,solo

def get_feats(h,solo,d,small=False):
    rep={k:d["emb"][:,0].float() for k in h} if small else features(h,d)
    base=outs(h,rep)
    return base,solo.read(rep[4]).double()

def which(feat,solo,mode):
    return [feat[0],solo if mode==(4,) else feat[1],feat[2]]

def score_primary(d,feat,mode,y,order):
    dg=design(d["g"],d["law"],d["kn"],y,order)
    par=params(d["g"],feat,d["dt"],mode)
    ctx=post_context(d["g"],d["panel"],par,1-d["u3"])
    return scores(ctx,dg),ctx,par,dg

def quantiles(ctx,d,ps):
    g=d["g"];b=(g["w"],g["m"],g["t"])
    u=ps.expand(len(d["dt"]),-1);l=torch.zeros_like(u);h=torch.ones_like(u)
    # Solve in old log-BHB coordinates, then convert old rank to M1 units.
    l=(g["m"]-12*g["t"]).min(1).values[:,None].expand_as(u)
    h=(g["m"]+12*g["t"]).max(1).values[:,None].expand_as(u)
    for _ in range(44):
        m=(l+h)*.5;rank=cdf(b,m)
        right=post_cdf(ctx,rank,m,d["u3"])<u
        l=torch.where(right,m,l);h=torch.where(right,h,m)
    return from_u(d["law"],d["kn"],cdf(b,(l+h)*.5).clamp(1e-14,1-1e-14)).exp()

@torch.no_grad()
def metrics(d,feat,mode,y,order=128,n=8192):
    (bl,read,prob),ctx,par,dg=score_primary(d,feat,mode,y,order)
    levels=td([.05,.1,.25,.5,.75,.9,.95])
    qq=quantiles(ctx,d,levels);err=y-qq[:,3]
    u,_=gauss(96)
    m=quantiles(ctx,d,u)@gauss(96)[1]
    wis=.5*err.abs()
    for k,alpha in enumerate((.1,.2,.5)):
        l,h=qq[:,k],qq[:,-1-k];wis+=alpha*.5*(h-l)+(l-y).clamp_min(0)+(y-h).clamp_min(0)
    truth=torch.cat((d["panel"],y.log()[:,None]),1)
    es=energy(d["g"],d["law"],d["kn"],par,d["u3"],truth,p.sd[1],n)
    u,yb,_=dg;g=d["g"];ref,mu,sg,mass,logpr=ctx
    uy=u[:,-2:-1];target=yb[:,-2:-1]
    # Conditional transformed densities with respect to log BHB.
    _,slope=interp(cdf(d["law"],y.log()[:,None]),*d["kn"])
    density=pdf(d["law"],y.log()[:,None])*slope
    dz=torch.special.ndtri(uy);ratio=(pdf(ref,target)/pdf((g["w"],g["m"],g["t"]),target).clamp_min(1e-300))
    rg=torch.exp(.5*(dz.square()-((dz-mu[:,None])/sg[:,None]).square()))/sg[:,None]
    coeff=torch.stack((ratio[:,0],rg[:,0],(y<3)/d["u3"].clamp_min(1e-12),(y>=3)/(1-d["u3"]).clamp_min(1e-12)),1)
    logjoint=(density[:,0]*(mass*coeff).sum(1)).clamp_min(1e-300).log()+logpr
    jac=sum(math.log(v) for v in p.sd[2:])
    # Conditional importance integration in the observed coordinate's native basis.
    lm=y.new_zeros(len(y))
    for j in range(3):
        mask=torch.arange(3,device=y.device)==j
        for start in range(0,len(y),12):
            ix=slice(start,start+12)
            lm[ix]+=masked_posterior(take(g,ix),d["panel"][ix],mask,take(par,ix),uy[ix],d["u3"][ix],target[ix],
                                     sobol(128 if p.smoke else 2048,9276+j),marginal_only=True)
    return dict(blind=bl,read=read,risk=prob,brier=(prob-(y>=3).double()).square(),
                energy=es,median=qq[:,3],mean=m,mae=err.abs(),mean_square=(y-m).square(),
                coverage90=((y>=qq[:,0])&(y<=qq[:,-1])).double(),width90=qq[:,-1]-qq[:,0],wis=wis/3.5,
                njNLL=(-logjoint+jac+y.log())/4,mNLL=(-lm-density[:,0].clamp_min(1e-300).log()+jac+y.log())/4)

def a_scores(a,h,lam,y,order=128):
    with torch.no_grad():
        kn=calibrated(h(a["emb"]),a["n"].double(),lam)
        x,w=qgrid(y,order)
        return ((prior_u(a["law"],kn,x.log())-(x>=y[:,None]).double()).square()*w).sum(1)

def smoke_checks(d,h,solo,y,hp,a):
    with torch.no_grad():
        d=take(d,slice(0,8));y=y[:8];feat,s4=get_feats(h,solo,d)
        v0=score_primary(d,feat,(),y,160);v5=score_primary(d,feat,(5,),y,160)
        for a0,a5 in zip(v0[0],v5[0]):torch.testing.assert_close(a0,a5,atol=2e-7,rtol=2e-7)
        g=d["g"];law=(g["w"],g["m"],g["t"])
        identity=dict(d,law=law,kn=calibrated(feat[0][:,:6]*0,d["dt"],0.))
        identity["u3"]=prior_u(law,identity["kn"],torch.full_like(y[:,None],math.log(3)))[:,0]
        (bl,read,_),ctx,par,dg=score_primary(identity,feat,(),y,200)
        analytic=p.crps(ctx[0],y)
        torch.testing.assert_close(read,analytic,atol=2e-6,rtol=1e-6)
        torch.testing.assert_close(bl,p.crps(law,y),atol=2e-6,rtol=1e-6)
        xx=dg[0][:,-2:];bb=dg[1][:,-2:]
        for mask in ([False]*3,[False,True,True],[True]*3):
            f=masked_posterior(g,d["panel"],torch.tensor(mask,device="cuda"),par,xx,identity["u3"],bb,sobol(128,93))
            assert torch.isfinite(f).all() and (f>=0).all() and (f<=1+1e-10).all()
            if not any(mask):torch.testing.assert_close(f,xx)
        ax=take(a,slice(0,8));zero=a_scores(ax,hp,0.,ax["y"].double(),200)
        torch.testing.assert_close(zero,p.crps(ax["law"],ax["y"].double()),atol=2e-6,rtol=1e-6)
        met=metrics(d,feat,(2,4,5),y,64,256)
        assert all(torch.isfinite(t).all() for t in met.values())
        say("invariants",bridge_max=float((read-analytic).abs().max()),M5_max=float((v0[0][1]-v5[0][1]).abs().max()))

def run():
    start=time.time()
    smoke=p.smoke
    pp,a,b=train_data();y=b["y"].double();w=b["weight"];n=len(y)
    say("inputs_ready",rows=[len(pp["g"]),len(a["g"]),n])
    oof={k:y.new_zeros(n) for k in ("v0","vfull","gain0","gainfull","risk0","riskfull")}
    folds=range(1) if smoke else range(10)
    for f in [*folds,-1]:
        path=HERE/f"{SEED}-fold{f}_PRIVATE.pt"
        if f>=0 and not smoke and path.exists() and (HERE/f"{SEED}-policybase-{f}_PRIVATE.pt").exists():
            saved=torch.load(path,weights_only=True,map_location="cuda")
            te=b["g"]==f
            for k in oof:oof[k][te]=saved[k]
            continue
        tick=time.time()
        prior,mods=pretrain(pp,pp["g"]!=f,smoke)
        hp,lam=fit_prior(prior,a,a["g"]!=f,smoke)
        with torch.no_grad():d=prepare_b(a,b,hp,lam)
        h,solo=fit_system(d,mods,b["g"]!=f,y,w,b["fold"],False,smoke)
        if smoke:
            smoke_checks(d,h,solo,y,hp,a)
            with torch.no_grad():mini=take(d,slice(0,8));feat,_=get_feats(h,solo,mini);vv=value(mini,feat,(2,4,5),8,16)
            fit_policy(h[3],(mini["emb"],mini["q"]),y[:8]*0,vv,w[:8],True)
            say("smoke_complete",seconds=time.time()-start);return
        if f>=0:
            with torch.no_grad():
                te=b["g"]==f;dv=take(d,te);feat,_=get_feats(h,solo,dv)
                for label,mode in (("0",()),("full",(2,4,5))):
                    (blind,read,pr),_,_,_=score_primary(dv,feat,mode,y[te],80)
                    oof["gain"+label][te]=blind-read
                    oof["risk"+label][te]=(pr-(y[te]>=3).double()).square()
                    oof["v"+label][te]=value(dv,feat,mode,128,64)
                save(path,{k:v[te] for k,v in oof.items()})
            say("fold_complete",fold=f,seconds=time.time()-tick)
        else:
            linear,linear_solo=fit_system(d,mods,b["g"]!=f,y,w,b["fold"],True,False)
            policy_heads={};policy_ref={}
            for label in ("0","full"):
                cvpred=torch.empty_like(y)
                for fold in range(10):
                    test=b["g"]==fold;t=~test
                    # Initialize policy from the matching fold-exclusive pretraining state.
                    cc=torch.load(HERE/f"{SEED}-policybase-{fold}_PRIVATE.pt",weights_only=True,map_location="cuda")
                    ph=copy.deepcopy(mods[3]);ph.load_state_dict(cc)
                    ph=fit_policy(ph,(d["emb"][t],d["q"][t]),oof["gain"+label][t],oof["v"+label][t],w[t],False)
                    cvpred[test]=policy(ph,take(d,test),oof["v"+label][test])
                policy_ref[label]=cvpred
                policy_heads[label]=fit_policy(copy.deepcopy(mods[3]),(d["emb"],d["q"]),oof["gain"+label],oof["v"+label],w,False)
            _,groups=b["person"].unique(return_inverse=True)
            def convincing(diff):
                sw=y.new_zeros(int(groups.max())+1).scatter_add_(0,groups,w)
                by=torch.zeros_like(sw).scatter_add_(0,groups,w*diff)/sw
                return bool(by.mean()>by.std()/math.sqrt(len(sw)))
            selected="M245_M3" if convincing(oof["gainfull"]-oof["gain0"]) and convincing(oof["risk0"]-oof["riskfull"]) else "bridge_M3"
            ck=HERE/f"{SEED}-frozen.pt"
            save(ck,dict(lam=lam,selected=selected,prior=hp.state_dict(),heads={k:v.state_dict() for k,v in h.items()},solo=solo.state_dict(),
                 policy={k:v.state_dict() for k,v in policy_heads.items()},refs=policy_ref,linear={k:v.state_dict() for k,v in linear.items()},
                 linear_solo=linear_solo.state_dict(),value_ref={key:oof[key] for key in ("v0","vfull")}))
            freeze_sha=hashlib.sha256(ck.read_bytes()).hexdigest()
            say("frozen",sha256=freeze_sha)
            for sp in ("dev","outer"):
                ae,be=eval_data(sp)
                with np.load(HERE/"postfreeze_scores_PRIVATE.npz") as labs:ya,ye=[td(labs[f"{sp}_{k}"]) for k in "AB"]
                with torch.no_grad():
                    ed=prepare_b(ae,be,hp,lam);feat,sol=get_feats(h,solo,ed)
                    tiny,ts=get_feats(linear,linear_solo,ed,True)
                    ar=a_scores(ae,hp,lam,ya,180)
                    for stage,mode in list(MODES.items())+[("linear2",(2,)),("linear4",(4,)),("linear5",(5,))]:
                        fs=which(tiny,ts,mode) if stage.startswith("linear") else which(feat,sol,mode)
                        row=metrics(ed,fs,mode,ye,160,16384)
                        row.update(A=ar,policy=be["old_policy"],train_policy=be["old_train_policy"])
                        store_np(HERE/f"{SEED}-{sp}-{stage}_PRIVATE.npz",row)
                        if stage in ("bridge","M245"):
                            label="0" if stage=="bridge" else "full"
                            vv=value(ed,fs,mode,256,96)
                            for sign,sc,tr in (("value",vv,oof["v"+label]),("M3",policy(policy_heads[label],ed,vv),policy_ref[label])):
                                store_np(HERE/f"{SEED}-{sp}-{stage}_{sign}_PRIVATE.npz",dict(row,policy=sc,train_policy=tr))
            assert hashlib.sha256(ck.read_bytes()).hexdigest()==freeze_sha
            audit=dict(seed=SEED,seconds=time.time()-start,gate=lam,selected=selected,sha256=freeze_sha,peak_mib=torch.cuda.max_memory_reserved()/2**20,
                params={k:sum(v.numel() for name,v in h[k].named_parameters() if not name.startswith("aux")) for k in h},
                supervised={k:sum(v.numel() for v in h[k].read.parameters()) for k in h},
                available_null=float((~d["g"]["live"]).double().mean()))
            (HERE/f"{SEED}-done.json").write_text(json.dumps(audit,indent=2))
            say("complete",**audit)
        if f>=0:save(HERE/f"{SEED}-policybase-{f}_PRIVATE.pt",mods[3].state_dict())
if __name__=="__main__":run()
