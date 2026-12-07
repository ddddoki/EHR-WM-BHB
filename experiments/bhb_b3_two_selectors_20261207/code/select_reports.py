"""GPU adaptations of OracleImitator and EIG-Cost for a single report per window."""
from pathlib import Path
import gzip
import json
import pickle
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
TMP=HERE.parents[4]/"tmp"
PRIVATE=TMP/HERE.name
SEEDS=(1204,4921,7351)
sys.path.insert(0,str(HERE.parent/"bhb_circuits_eddi_20261204"))
from fit_eddi import inputs


def read(path):
    with gzip.open(path,"rb") as f:return pickle.load(f)


def key(r):return (r["pid"],r["win"],r["target"],r["mode"])
def t(a):return torch.as_tensor(a,device="cuda",dtype=torch.float32)


def make_data():
    from collections import Counter
    rows,_,mu,sd=read(TMP/"bhb_five/cases_PRIVATE.pgz")
    train=[r for r in rows if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    outer=[r for r in read(TMP/"bhb_fixed_risk_five_20261204/outer-rows_PRIVATE.gz")["B"] if r["mode"]=="natural"]
    assert not {r["pid"] for r in train}&{r["pid"] for r in outer}
    assert (len(train),len({r["pid"] for r in train}),len(outer))==(147,102,47)
    keys=read(TMP/"bhb_large_pretrain_20261204/train-B-keys_PRIVATE.gz")
    assert [key(r) for r in train]==[key(r) for r in keys if r["mode"]=="natural"]
    assert all(all(tm<=0 for tm,_ in r["seq"]) for r in train+outer)
    target_counts=Counter((r["pid"],r["target"]) for r in train);nper=Counter(p for p,y in target_counts)
    w=np.array([1/(nper[r["pid"]]*target_counts[r["pid"],r["target"]]) for r in train]);w/=w.mean()
    train_x=inputs(train,True)[:,:-1]
    # Explicitly exclude both the panel and the outcome from test inputs.
    test_x=inputs([{k:v for k,v in r.items() if k not in ("px","y")} for r in outer],False)[:,:-1]
    assert np.isnan(test_x[:,-3:]).all()
    valid=np.isfinite(train_x);weight=w[:,None]*valid
    mean=np.nansum(weight*train_x,axis=0)/weight.sum(0).clip(1)
    std=np.sqrt(np.nansum(weight*(train_x-mean)**2,axis=0)/weight.sum(0).clip(1)).clip(.1)
    def features(x):return t(np.nan_to_num((x-mean)/std)),t(np.isfinite(x))
    y=np.array([r["y"] for r in train]);classes=torch.bucketize(t(y),t([1.,3.]),right=True)
    return features(train_x),features(test_x),classes,t(w),outer,y,(train_x[:,-3:]-mu[2:])/sd[2:]


class Student(nn.Module):
    def __init__(self,d):
        super().__init__()
        layers=[]
        for size in (2*d,256,256,256):
            layers.extend((nn.Linear(size,256),nn.ReLU(),nn.Dropout(.1)))
        self.trunk=nn.Sequential(*layers);self.action=nn.Linear(256,2);self.label=nn.Linear(256,3)

    def forward(self,x,m):
        h=self.trunk(torch.cat((x*m,m),-1));return self.action(h),self.label(h)


class EIG(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.classifier=nn.Sequential(nn.Linear(2*d,256),nn.ReLU(),nn.BatchNorm1d(256),nn.Dropout(.3),
                  nn.Linear(256,128),nn.ReLU(),nn.BatchNorm1d(128),nn.Dropout(.3),
                  nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3))
        self.encoder=nn.Sequential(nn.Linear(2*d,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU())
        self.center=nn.Linear(64,48);self.logvar=nn.Linear(64,48)
        self.decoder=nn.Sequential(nn.Linear(48+d,64),nn.ReLU(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,d))

    def classify(self,x,m):return self.classifier(torch.cat((x*m,m),-1))
    def encode(self,x,m):
        h=self.encoder(torch.cat((x*m,m),-1));return self.center(h),self.logvar(h)


def step(loss,model,optimizer,clip=False):
    optimizer.zero_grad();loss.backward()
    grads=[p for p in model.parameters() if p.grad is not None]
    assert loss.isfinite() and grads and all(p.grad.isfinite().all() for p in grads)
    if clip:
        for p in grads:nn.utils.clip_grad_norm_([p],1.)
    optimizer.step()


def oracle_fit(x,m,y,w,gain,probe):
    model=Student(x.shape[1]-3).cuda();opt=torch.optim.Adam(model.parameters(),lr=.001)
    teacher=(t(gain)/.5).sigmoid()
    for epoch in range(1 if probe else 50):
        for ix in torch.randperm(len(x),device=x.device).split(64):
            action,p=model(x[ix,:-3],m[ix,:-3])
            label=torch.stack((1-teacher[ix],teacher[ix]),1)
            loss=-(label*action.log_softmax(-1)).sum(-1)+.5*F.cross_entropy(p,y[ix],reduction="none")
            step((w[ix]*loss).mean(),model,opt)
    return model.eval()


def eig_fit(x,mask,y,w,probe):
    model=EIG(x.shape[1]).cuda()
    opt=torch.optim.Adam(model.classifier.parameters(),lr=.0005)
    cw=(w.sum()/(3*torch.bincount(y,weights=w,minlength=3))).detach()
    for _ in range(1 if probe else 50):
        frac=.1+.9*torch.rand(len(x),1,device=x.device)
        m=((torch.rand_like(x)<frac)|(torch.rand(len(x),1,device=x.device)<.3))*mask
        loss=F.cross_entropy(model.classify(x,m),y,weight=cw,reduction="none")
        step((w*loss).mean(),model,opt)
    opt=torch.optim.Adam([*model.encoder.parameters(),*model.center.parameters(),*model.logvar.parameters(),*model.decoder.parameters()],lr=.0005)
    for epoch in range(1 if probe else 30):
        m=(torch.rand_like(x)<.95*torch.rand(len(x),1,device=x.device))*mask
        h,v=model.encode(x,m);z=h+(.5*v).exp()*torch.randn_like(h)
        pred=model.decoder(torch.cat((z,m),-1))
        hidden=w[:,None]*(mask-m)
        recon=(hidden*(x-pred).square()).sum()/hidden.sum().clamp_min(1)
        kl=-.5*(1+v-h.square()-v.exp()).mean(1)
        step(recon+.05*min(1.,(epoch+1)/10)*(w*kl).mean(),model,opt,True)
    return model.eval()


@torch.no_grad()
def eig_score(model,x,m,seed):
    def entropy(logits):
        lp=logits.log_softmax(-1);return -(lp.exp()*lp).sum(-1)
    assert m[:,-3:].count_nonzero()==0
    base=entropy(model.classify(x,m));h,v=model.encode(x,m)
    n=300
    gen=torch.Generator(device=x.device).manual_seed(seed+3901)
    # Common random numbers across reports reduce noise in the cross-window rank.
    noise=torch.randn(n,48,device=x.device,generator=gen)
    error=torch.randn(n,3,device=x.device,generator=gen)
    z=h[:,None]+(.5*v[:,None]).exp()*noise
    mm=m[:,None].expand(-1,n,-1);xx=x[:,None].expand_as(mm)
    sim=model.decoder(torch.cat((z,mm),-1))[:,:,-3:]+.1*error
    scores=[]
    for j in range(3):
        new=xx.clone();mask=mm.clone();new[:,:,j-3]=sim[:,:,j];mask[:,:,j-3]=1
        post=entropy(model.classify(new.flatten(0,1),mask.flatten(0,1))).view(len(x),n)
        scores.append(base-post.mean(1)-.005)
    return torch.stack(scores,1).amax(1)


def main():
    (x,m),(xx,mm),y,w,outer,yraw,stdpanel=make_data()
    method=sys.argv[1];probe="--probe" in sys.argv
    gain=None
    if method=="OracleImitator":
        if probe:gain=np.linspace(-1,1,len(y))
        else:
            with np.load(PRIVATE/"teacher_PRIVATE.npz") as f:
                np.testing.assert_allclose(f["y"],yraw,rtol=2e-6)
                np.testing.assert_allclose(f["panel"],stdpanel,atol=2e-5)
                gain=f["gain"]
    all_scores=[]
    for seed in SEEDS[:1] if probe else SEEDS:
        torch.manual_seed(seed)
        if method=="OracleImitator":
            model=oracle_fit(x,m,y,w,gain,probe)
            with torch.no_grad():out=model(xx[:,:-3],mm[:,:-3])[0].softmax(-1)[:,1]
        elif method=="EIG-Cost":
            model=eig_fit(x,m,y,w,probe);out=eig_score(model,xx,mm,seed)
        else:raise ValueError(method)
        assert out.isfinite().all() and out.std()>0
        all_scores.append(out.detach().cpu().numpy())
        if not probe:torch.save(model.state_dict(),PRIVATE/f"{seed}-{method}_PRIVATE.pt")
    if probe:print(method,"GPU loss/gradient and held-blind inference probe passed.");return
    np.savez_compressed(PRIVATE/f"{method}_PRIVATE.npz",keys=np.asarray([key(r) for r in outer]),
                       score=np.mean(all_scores,axis=0,dtype=np.float64),members=np.stack(all_scores))
    print(method,"fit and inference completed on",torch.cuda.get_device_name(),flush=True)


if __name__=="__main__":main()
