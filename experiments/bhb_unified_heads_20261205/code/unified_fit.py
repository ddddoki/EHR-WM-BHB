"""Independent report modules and their combination, conditional on frozen priors."""
import copy
import math
import torch
from torch.nn import functional as F
from data import p
from laws import (td,calibrated,get_geom,params,post_context,post_cdf,design,scores,sample,sobol,
                  coordinates,physical,spline,qgrid,gauss,prior_u,invcdf,cdf,from_u,pdf,C)

def take(d,i):
    if isinstance(d,dict):return {k:take(v,i) for k,v in d.items()}
    if isinstance(d,tuple):return tuple(take(v,i) for v in d)
    return d[i]

def prepare_b(a,b,prior,lam):
    i=b["aidx"];law=p.at(a["law"],i)
    with torch.no_grad():kn=calibrated(prior(a["emb"][i]),a["n"][i].double(),lam)
    g=get_geom(b["joint"]);q=b["q"].double()
    result=dict(g=g,law=law,kn=kn,dt=(q[:,0]-q[:,1]).abs(),q=q,emb=b["emb"],panel=b["panel"].double())
    result["u3"]=prior_u(law,kn,torch.full_like(q[:,:1],math.log(3)))[:,0]
    return result

def features(heads,d):
    with torch.no_grad():return {k:h.rep(d["emb"],d["q"]).detach().float() for k,h in heads.items()}

def outs(heads,features):
    return [heads[k].read(features[k]).double() for k in (2,4,5)]

def checked_step(loss,opt,parameters):
    opt.zero_grad();loss.backward()
    assert torch.isfinite(loss)
    norm=torch.nn.utils.clip_grad_norm_(parameters,2.,error_if_nonfinite=True)
    opt.step()
    return float(norm)

def fit_report(d,y,w,heads,hf,stage,mode,smoke,upstream=None):
    h=heads[stage];train=list(h.read.parameters());opt=torch.optim.AdamW(train,lr=.002,weight_decay=.03)
    w=w/w.sum();dg=design(d["g"],d["law"],d["kn"],y,40)
    with torch.no_grad():base=[v.detach() for v in outs(heads,hf)]
    if upstream is not None:base[0]=upstream
    at={2:0,4:1,5:2}[stage]
    if stage==5:
        inp=params(d["g"],base,d["dt"],tuple(k for k in mode if k!=5))
        worlds=[]
        for seed in (220,392):
            r,ylog=sample(d["g"],d["law"],d["kn"],inp,d["u3"],sobol(256 if smoke else 1024,seed))
            worlds.append((coordinates(d["g"],r),ylog))
        gen=torch.Generator(device="cuda").manual_seed(4921)
        perm=torch.randperm(worlds[0][0].shape[1],device="cuda",generator=gen)
        truth=torch.cat((d["panel"],(y.log()/p.sd[1])[:,None]),1)
    first=None
    for it in range(2 if smoke else 65):
        v=list(base);v[at]=h.read(hf[stage]).double()
        par=params(d["g"],v,d["dt"],mode)
        ctx=post_context(d["g"],d["panel"],par,1-d["u3"])
        blind,read,risk=scores(ctx,dg)
        if stage==2:loss=w@(read/3.104-.045*ctx[-1])
        elif stage==4:loss=w@((risk-(y>=3).double()).square()+.12*read/3.104)
        else:
            genw=[]
            for z,ylog in worlds:
                nu,_=spline(z[:,:,2],z,par)
                r=physical(d["g"],torch.cat((z[:,:,:2],nu[:,:,None]),2))
                genw.append(torch.cat((r,(ylog/p.sd[1])[:,:,None]),2))
            en=.5*sum((r-truth[:,None]).norm(dim=2).mean(1) for r in genw)-.5*(genw[0]-genw[1][:,perm]).norm(dim=2).mean(1)
            loss=w@(en-.075*ctx[-1])
        loss+=.01*(w@v[at].square().mean(1))
        norm=checked_step(loss,opt,train)
        if first is None:first=norm
    assert first>1e-12 or (stage==5 and d["g"]["live"].all())
    return h

@torch.no_grad()
def value(d,feat,mode,n=96,order=48):
    # Approximate E_panel integral (posterior CDF - prior CDF)^2 dy with common Sobol panels.
    out=[];grid=sobol(n,5839);t,w=gauss(order);ly=(t/(1-t)).log();weight=w/(1-t).square()
    for start in range(0,len(d["dt"]),12):
        ix=slice(start,start+12);q=take(d,ix);par=params(q["g"],[f[ix] for f in feat],q["dt"],mode)
        r,_=sample(q["g"],q["law"],q["kn"],par,q["u3"],grid)
        num=len(r)
        repeat=torch.arange(num,device="cuda").repeat_interleave(n)
        ctx=post_context(take(q["g"],repeat),r.reshape(-1,3),take(par,repeat),1-q["u3"][repeat])
        u=prior_u(q["law"],q["kn"],ly.expand(num,-1));yb=invcdf((q["g"]["w"],q["g"]["m"],q["g"]["t"]),u)
        post=post_cdf(ctx,u[repeat],yb[repeat],q["u3"][repeat])
        out.append(((post-u[repeat]).square()@weight).reshape(num,n).mean(1))
    return torch.cat(out)

def fit_policy(head,x,y_real,v,w,smoke):
    w=w/w.sum()
    # Distil simulated frozen-backend value into the million-parameter policy encoder,
    # then anchor residual learning on honest realized gains.
    emb,q=x
    for par in head.parameters():par.requires_grad_(True)
    opt=torch.optim.AdamW(head.parameters(),lr=.00018)
    for _ in range(2 if smoke else 30):
        pred=head(emb,q).squeeze(1)
        checked_step(w@F.smooth_l1_loss(pred,v,reduction="none"),opt,head.parameters())
    with torch.no_grad():rep=head.rep(emb,q)
    head.supervised();train=list(head.read.parameters());opt=torch.optim.AdamW(train,lr=.001)
    for _ in range(2 if smoke else 55):
        r=head.read(rep).squeeze(1).double()
        checked_step(w@(F.smooth_l1_loss(r,y_real-v,beta=.25,reduction="none")+.15*r.square()),opt,train)
    return head

@torch.no_grad()
def policy(head,d,v):return v+head(d["emb"],d["q"]).squeeze(1)

def masked_posterior(g,r,mask,par,u,u3,yb,grid,marginal_only=False):
    """Marginalize missing physical channels by conditional Gaussian-mixture importance sampling."""
    if not mask.any():return u
    if mask.all():return post_cdf(post_context(g,r,par,1-u3),u,yb,u3)
    det=~mask;L=g["L"];cov=L@L.transpose(1,2)
    xo=g["center"][:,None]+(g["off"]@g["V"])@L.transpose(1,2)
    aa=cov[:,mask][:,:,mask];ca=cov[:,det][:,:,mask]
    eps=r[:,None,mask]-xo[:,:,mask]
    inv=torch.linalg.inv(aa)
    ck=(g["w"].log()-.5*((eps@inv)*eps).sum(2)).softmax(1)
    mu=xo[:,:,det]+(eps@inv)@ca.transpose(1,2)
    chol=torch.linalg.cholesky(cov[:,det][:,:,det]-ca@inv@ca.transpose(1,2))
    n=len(grid);ix=(grid[None,:,0,None]>ck.cumsum(1)[:,None]).sum(2).clamp_max(ck.shape[1]-1)
    missing=mu.gather(1,ix[:,:,None].expand(-1,-1,int(det.sum())))+torch.special.ndtri(grid[None,:,1:1+int(det.sum())])@chol.transpose(1,2)
    full=r[:,None].expand(-1,n,-1).clone();full[:,:,det]=missing
    rep=torch.arange(len(r),device=r.device).repeat_interleave(n);gg=take(g,rep)
    pp=take(par,rep);rr=full.flatten(0,1)
    ctx=post_context(gg,rr,pp,1-u3[rep])
    plain=dict(pp,rho=pp["rho"]*0,alpha=pp["alpha"]*0,spline=pp["spline"]*0)
    den=post_context(gg,rr,plain,1-u3[rep])[-1]
    lr=(ctx[-1]-den).reshape(len(r),n)
    if marginal_only:
        logm=(g["w"].log()-.5*((eps@inv)*eps).sum(2)).logsumexp(1)
        logm-=.5*(int(mask.sum())*C+torch.linalg.slogdet(aa).logabsdet)
        return logm+lr.logsumexp(1)-math.log(n)
    weights=lr.softmax(1)
    c=post_cdf(ctx,u[rep],yb[rep],u3[rep])
    return (weights[:,:,None]*c.reshape(len(r),n,-1)).sum(1)
