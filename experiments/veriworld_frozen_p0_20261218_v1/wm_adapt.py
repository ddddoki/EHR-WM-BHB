"""Compact BHB adapters from veriworld_wm_20261217_v1/fit.py.
R2 and the selected backbone should be on PYTHONPATH. Loading one adapter
does not pull in the others. Each fit receives training examples only.
"""
import torch
from torch import nn
import torch.nn.functional as F
import world as w
import evaluate as e

def init(kind):
    global AdditiveActionEHRWorldModel,WorldModel,ModelSpec,ContinuousActionFeature
    assert hasattr(e,'simulate') and hasattr(e,'pack')
    if kind=='EHR':
        from experiments.models import AdditiveActionEHRWorldModel
    if kind=='Health':
        from health.nn import WorldModel
        from health.specs import ModelSpec, ContinuousActionFeature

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
    x,tr,_,r,y,ym,ys,wt,_=data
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
