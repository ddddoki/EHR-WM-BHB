"""Task adapters over the archived model's history tokens."""
import copy
import math
import os
import torch
from torch import nn
from torch.nn import functional as F
from data import p,SEED,say
from model import Block
from laws import td,calibrated,cdf,qgrid

class Head(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.k=k
        self.query=nn.Linear(4,224)
        self.blocks=nn.ModuleList([Block(224,640,7) for _ in range(2)])
        self.read=nn.Sequential(nn.Linear(224,64),nn.GELU(),nn.Linear(64,{2:12,3:1,4:10,5:18}[k]))
        self.aux=nn.Linear(224,12)
    def rep(self,e,q):
        mask=e.abs().sum(-1)>0
        x=e.float().clone()
        x[:,0]=x[:,0]+self.query(torch.cat((q,q[:,:1]-q[:,1:2]),1).float())
        for block in self.blocks:x=block(x,mask[:,None,:])
        return x[:,0].float()
    def forward(self,e,q):return self.read(self.rep(e,q)).double()
    def supervised(self):
        self.eval().requires_grad_(False);self.read.requires_grad_(True)
        nn.init.zeros_(self.read[-1].weight);nn.init.zeros_(self.read[-1].bias)
        return self

class PriorHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.h=nn.Sequential(nn.Linear(224,64),nn.GELU())
        self.out=nn.Linear(64,6);self.aux=nn.Linear(64,4)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,e):return self.out(self.h(e[:,0].float()))

def pretrain(ds,ix,smoke):
    heads={k:Head(k).cuda() for k in (2,3,4,5)}
    prior=PriorHead().cuda()
    train=list(prior.parameters())+[v for h in heads.values() for v in h.parameters()]
    opt=torch.optim.AdamW(train,lr=.0005,weight_decay=.012)
    ids=ix.nonzero().flatten()
    # Distinct cutoffs only, multiple true sparse and rich views of each history.
    batch=512 if not smoke else 24
    # Use independent history thinning and network dropout for the replicated views.
    free,total=torch.cuda.mem_get_info()
    memory_budget=min(.82*total,.86*free)
    views=1 if smoke else 4
    for ep in range(1 if smoke else 12):
        perm=ids[torch.randperm(len(ids),device="cuda")]
        for it,ii in enumerate(perm.split(batch)):
            if smoke and it>0:break
            torch.cuda.reset_peak_memory_stats()
            initial=torch.cuda.memory_allocated()
            ii=ii.repeat_interleave(views)
            sparse=ds["sparse"][ii];rich=ds["emb"][ii]
            view=torch.where(torch.rand(len(ii),1,1,device="cuda")<.65,sparse,rich)
            keep=torch.rand(len(ii),5,1,device="cuda")>.12
            view=torch.cat((view[:,:1],view[:,1:]*keep),1)
            fval=ds["fval"][ii].clamp(-8,8);mask=ds["fmask"][ii].float()
            # Fit the proxy threshold on pretraining training rows only.
            if ep==0 and it==0:
                cut=torch.stack([ds["fval"][:,j][ix&ds["fmask"][:,j].bool()].quantile(.75) for j in range(4)])
            target=(fval>cut).float()
            q=ds["q"][ii].clone()
            q[:,0]=ds["ftime"][ii].amax(1)
            def avg(v):return (v*mask).sum()/mask.sum().clamp_min(1)
            opt.zero_grad()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                h=prior.h(view[:,0].float())
                loss=avg(F.smooth_l1_loss(prior.aux(h).float(),fval,reduction="none"))
                loss+=.1*F.mse_loss(h.float(),prior.h(rich[:,0].float()).detach().float())
                for k,head in heads.items():
                    rep=head.rep(view,q)
                    raw=head.aux(rep).float();m,ls,logit=raw.chunk(3,1);ls=ls.clamp(-2,2)
                    nll=.5*((fval-m)*(-ls).exp()).square()+ls
                    rec=avg(nll)
                    if k==4:rec=rec+avg(F.binary_cross_entropy_with_logits(logit,target,reduction="none"))
                    if k==5:rec=rec+avg(F.smooth_l1_loss(m,fval,reduction="none"))
                    loss+=rec+.06*(1-F.cosine_similarity(rep.float(),rich[:,0].detach().float())).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(train,2.,error_if_nonfinite=True);opt.step()
            if ep==0 and it==0 and not smoke:
                measured=torch.cuda.max_memory_allocated()
                views=max(1,min(int(os.getenv("BHB_VIEW_LIMIT","48")),int(.84*views*(memory_budget-initial)/max(1,measured-initial))))
                say("view_batch",patients_per_step=batch,views=views,probe_peak_mib=measured/2**20)
            if ep==0 and it==1 and not smoke:
                say("measured_batch",views=views,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if ep in (0,11):say("pretrain_epoch",epoch=ep+1,rows=len(ids))
    return prior.eval(),{k:h.supervised() for k,h in heads.items()}

def fit_prior(head,d,allow,smoke):
    from laws import interp
    y=d["y"].double();nodes,weights=qgrid(y,40)
    u=cdf(d["law"],nodes.log()); event=(nodes>=y[:,None]).double()
    def fit(selected):
        h=copy.deepcopy(head);opt=torch.optim.Adam(h.parameters(),lr=.0015)
        for _ in range(2 if smoke else 48):
            knots=calibrated(h(d["emb"][selected]),d["n"][selected].double(),.5)
            f=interp(u[selected],*knots)[0]
            score=((f-event[selected]).square()*weights[selected]).sum(1)
            w=d["weight"][selected];loss=w@score/w.sum()+.16*(knots[1]-knots[0]).square().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True);opt.step()
        return h.eval()
    # Fit and select pullback on training people only, on each outer fit partition.
    ids=allow.nonzero().flatten();out=y.new_zeros(len(y),3)
    for i in range(3):
        te=allow&(d["fold"]==i);tr=allow&~te
        h=fit(tr)
        with torch.no_grad():
            for j,lam in enumerate((0.,.25,.5)):
                knots=calibrated(h(d["emb"][te]),d["n"][te].double(),lam)
                out[te,j]=((interp(u[te],*knots)[0]-event[te]).square()*weights[te]).sum(1)
    _,ip=d["person"][ids].unique(return_inverse=True)
    w=d["weight"][ids];n=int(ip.max())+1
    sw=y.new_zeros(n).scatter_add_(0,ip,w)
    by=y.new_zeros(n,3).index_add_(0,ip,out[ids]*w[:,None])/sw[:,None]
    best=int(by.mean(0).argmin());diff=by-by[:,best:best+1]
    ok=diff.mean(0)<=diff.std(0)/math.sqrt(n)+1e-12
    lam=(0.,.25,.5)[int(ok.nonzero()[0].item())]
    return fit(allow),lam
