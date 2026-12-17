"""Fit-only scaling, locked 3-seed comparison. Requires the R2 world and evaluate modules plus the two upstream repositories on PYTHONPATH."""
import os,sys,time,math
from pathlib import Path
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
import world as w
import evaluate as e
from experiments.models import AdditiveActionEHRWorldModel
from health.nn import WorldModel
from health.specs import ModelSpec, ContinuousActionFeature
torch.set_float32_matmul_precision('highest')
os.umask(0o077)
SEEDS=(1204,4921,7351)
def split(i):
    a=np.load('input_PRIVATE.npz')
    test=np.arange(len(a['pid']))<47 if i<0 else a['fold']==i
    assert set(a['pid'][test]).isdisjoint(a['pid'][~test])
    tr,te=[torch.as_tensor(np.flatnonzero(u),device='cuda') for u in (~test,test)]
    q,ev,p,y,wt=map(w.gpu,[a[k] for k in ('q','ev','panel','y','w')])
    j=ev[:,:,0].long();v=ev[:,:,1].clone()
    for k in (1,3,4,5):
        u=v[tr][j[tr]==k]
        assert len(u)>1
        v[j==k]=((v[j==k]-u.mean())/u.std().clamp_min(.05)).clamp(-5,5)
    t=ev[:,:,2]
    gap=torch.cat([torch.zeros_like(t[:,:1]),t[:,1:]-t[:,:-1]],1)
    xv=torch.stack([v,t,gap],-1)*(j>0)[:,:,None]
    cen=p[tr].median(0).values;scale=(p[tr]-cen).abs().median(0).values.clamp_min(1)*1.4826
    ym=y[tr].log().mean();ys=y[tr].log().std().clamp(.12,1.)
    return (q,j,xv),tr,te,(p-cen)/scale,(y.log()-ym)/ys,ym,ys,wt/wt[tr].mean(),y
class Adapter(nn.Module):
    def __init__(self,kind,ntypes=6):
        super().__init__()
        self.kind=kind; self.ntypes=ntypes
        # 6 type indicators, value, relative time, inter-event time
        if kind=='EHR':
            self.core=AdditiveActionEHRWorldModel(state_dim=2*(ntypes+3),n_actions=3,latent_dim=32,n_continuous=0)
        else:
            spec=ModelSpec(state_continuous=['x%d'%i for i in range(ntypes+3)],
                action_continuous=[ContinuousActionFeature('time%d'%i,0,1) for i in range(3)],reward_continuous=['y'])
            self.core=WorldModel(spec,dict(obs_embed_dim=32,action_embed_dim=16,hidden_dim=64,categorical_embed_dim=8,
                 transformer_layers=2,transformer_heads=4,max_seq_len=48,continuous_trunk_dims=[64,32]))
        self.out=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.SiLU(),nn.Linear(64,48))
        self.register_buffer('bias',w.gpu([-.9,-.3,.3,.9]))
    def forward(self,x,ix):
        q,j,v=[a[ix] for a in x]
        z=torch.cat([F.one_hot(j,self.ntypes).float(),v],dim=-1)
        valid=j>0;valid[:,0]=True
        idx=torch.arange(len(j),device='cuda');last=valid.sum(1)-1
        c=self.core
        if self.kind=='EHR':
            avg=z.cumsum(1)/torch.arange(1,z.size(1)+1,device='cuda')[None,:,None]
            h=torch.cat((z,avg),-1)
            # encode current/previous observed event states, never padding
            state=c.encoder(torch.stack([h[idx,last],h[idx,(last-1).clamp_min(0)]],1))
            lat,_=c._step(state[:,0],state[:,0]-state[:,1],q)
        else:
            tok=c.state_encoder(z,torch.ones_like(z),z[:,:,:0],z[:,:,:0])
            h=c.temporal_encoder(tok,valid.float())[idx,last]
            lat=c.predict_next(h,q,torch.ones_like(q),q[:,:0],q[:,:1])
        u=self.out(lat).view(-1,4,12)
        return (u[:,:,0].log_softmax(1),3*torch.tanh(u[:,:,1:4]/3),.10+1.9*torch.sigmoid(u[:,:,4:7]-.5),
           (u[:,:,7]+self.bias).sort(1).values.clamp(-4,4),.65*torch.tanh(u[:,:,8:11]),.08+1.45*torch.sigmoid(u[:,:,11]-.4))
def loss(f,r,y,wt):
    l,m,s,p=w.cond(f,r.clamp(-6,6));y=y.clamp(-5,5)
    return ((-w.logden(l,m,s,y)-.35*p-.6*w.logden(*w.marginal(f),y))*wt).mean()
def learn(kind,seed,data,smoke=False):
    x,tr,te,r,y,ym,ys,wt,truth=data
    torch.manual_seed(seed)
    net=(w.World() if kind=='VW' else Adapter(kind)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    for epoch in range(16):
        for b in tr[torch.randperm(len(tr),device='cuda')].split(32):
            opt.zero_grad(set_to_none=True)
            obj=loss(net(x,b),r[b],y[b],wt[b]);obj.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            if smoke:
                assert torch.isfinite(obj) and obj.is_cuda and norm>0
                pars=[p.grad for p in net.parameters() if p.grad is not None]
                assert len(pars)>8 and all(g.is_cuda and g.isfinite().all() for g in pars)
                assert any(p.grad is not None and p.grad.abs().sum()>0 for p in (net.enc if kind=='VW' else net.core).parameters())
                w.log('gradient_pass',model=kind,card=torch.cuda.get_device_name(),n=len(b),gradients=len(pars))
                return
            opt.step()
    return net.eval()
def run(kind,i):
    data=split(i)
    x,tr,te,r,y,ym,ys,wt,truth=data
    name=kind+'_'+str(i)
    nets=[]
    for seed in SEEDS:
        model=learn(kind,seed,data)
        torch.save(model.state_dict(),name+'_'+str(seed)+'_PRIVATE.pt')
        nets.append(model)
        w.log('fit',model=kind,fold=i,seed=seed,peak_MB=torch.cuda.max_memory_allocated()//2**20)
    with torch.no_grad():
        f=e.pack(nets,x,te)
        pre=e.native(w.marginal(f),ym,ys)
        a,b=e.simulate(f,ym,ys,5839,512);c,d=e.simulate(f,ym,ys,6173,512)
        def quant(alpha):
            l,m,s=pre
            lo=(m-11*s).amin(1);hi=(m+11*s).amax(1)
            for _ in range(55):
                mid=.5*(lo+hi)
                test=(l.exp()*torch.special.ndtr((mid[:,None]-m)/s)).sum(1)<alpha
                lo=torch.where(test,mid,lo);hi=torch.where(test,hi,mid)
            return mid.exp()
        pred=dict(ix=te,V=.5*(a+c),MI=.5*(b+d),SD=quant(.75)-quant(.25),short=x[0][te,2]-x[0][te,0])
        assert all(u.isfinite().all() for u in pred.values()) and pred['V'].min()>=-1e-8
        torch.save(pred,name+'_preread_PRIVATE.pt')
        post=e.native(w.cond(f,r[te].double())[:3],ym,ys)
        t=truth[te].double().log()
        pred.update(blind=e.crps(pre,t),read=e.crps(post,t))
        assert all(u.isfinite().all() for u in pred.values()) and min(pred['blind'].min(),pred['read'].min())>=-1e-8
        np.savez_compressed(name+'_PRIVATE.npz',**{k:v.cpu().numpy() for k,v in pred.items()})
    w.log('verified',model=kind,fold=i,n=len(te))
if __name__=='__main__':
    kind=sys.argv[1];assert kind in ('VW','Health','EHR')
    learn(kind,1204,split(-1),True)
    if '--probe' not in sys.argv:
        for i in range(-1,5):run(kind,i)
        w.log('finished',model=kind)
