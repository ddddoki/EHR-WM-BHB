"""Time-aware event encoder and analytically conditioned Gaussian-mixture readout."""
import json,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.d=d; self.h=max(1,d//48)
        self.ln1=nn.LayerNorm(d);self.ln2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.Linear(d,3*d),nn.GELU(),nn.Dropout(.1),nn.Linear(3*d,d))
        self.drop=nn.Dropout(.1)
    def forward(self,x,mask):
        z=self.ln1(x);B,T,D=z.shape
        q,k,v=self.qkv(z).reshape(B,T,3,self.h,D//self.h).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:])
        x=x+self.drop(self.out(z.transpose(1,2).reshape(B,T,D)))
        return x+self.drop(self.ff(self.ln2(x)))

class Net(nn.Module):
    def __init__(self,d,depth):
        super().__init__();self.d=d
        self.channel=nn.Embedding(7,d);self.features=nn.Linear(7,d)
        self.blocks=nn.ModuleList([Block(d) for _ in range(depth)])
        self.norm=nn.LayerNorm(d);self.rec=nn.Linear(d,2)
        self.future=nn.Sequential(nn.Linear(d+5,d),nn.GELU(),nn.Linear(d,2))
        self.head=nn.Sequential(nn.Linear(d+3+5,d),nn.GELU(),nn.Dropout(.10),nn.Linear(d,14))
        bias=self.head[-1].bias
        with torch.no_grad():
            self.head[-1].weight.mul_(.10);bias.zero_()
    def encode(self,x,masked=None):
        t,channel,val,lag=x.unbind(-1);ids=channel.long()
        if masked is None:masked=torch.zeros_like(ids,dtype=torch.bool)
        v=val.masked_fill(masked,0.).clamp(-8,8)
        feats=torch.stack((v,t,lag,torch.sin(6.28*t),torch.cos(6.28*t),torch.exp(4*t),masked.float()),-1)
        tokens=self.channel(ids)+self.features(feats)
        cls=self.channel.weight[6].expand(len(x),1,-1)
        z=torch.cat((cls,tokens),1)
        mask=F.pad(ids!=0,(1,0),value=True)
        for block in self.blocks:z=block(z,mask)
        return self.norm(z)
    def pretrain(self,x,fval,ftime,fmask):
        valid=x[:,:,1]>0
        mask=(torch.rand_like(x[:,:,0])<.30)&valid
        z=self.encode(x,mask)
        def score(v,target):
            m,raw=v.float().unbind(-1);s=.15+F.softplus(raw)
            return .5*((target-m)/s).square()+s.log()
        reconstruction=score(self.rec(z[:,1:]),x[:,:,2].clamp(-8,8))
        eye=torch.eye(4,device=x.device).expand(len(x),-1,-1)
        features=torch.cat((z[:,:1].expand(-1,4,-1),eye,ftime.unsqueeze(-1)),-1)
        predictive=score(self.future(features),fval.clamp(-8,8))
        return (reconstruction*mask).sum(1)/mask.sum(1).clamp_min(1)+(predictive*fmask).sum(1)/fmask.sum(1).clamp_min(1)
    def params(self,x,q,geom):
        h=self.encode(x)[:,0];b=len(x);k=len(geom)
        raw=self.head(torch.cat((torch.cat((h,q),-1)[:,None].expand(-1,k,-1),geom.expand(b,-1,-1)),-1)).float()
        xm=3.5*torch.tanh(raw[...,:3]/3.5)
        diag=.15+F.softplus(raw[...,3:6]);L=torch.diag_embed(diag)
        L[...,1,0]=1.5*raw[...,6].tanh();L[...,2,0]=1.5*raw[...,7].tanh();L[...,2,1]=1.5*raw[...,8].tanh()
        ym=.45+3.2*torch.tanh(raw[...,9]/3.2)
        beta=.85*raw[...,10:13].tanh()
        condsd=.17+1.65*raw[...,13].sigmoid()
        return xm,L,ym,beta,condsd

def conditional(params,x):
    xm,L,ym,beta,s=params
    z=torch.linalg.solve_triangular(L,(x[:,None,:]-xm).unsqueeze(-1),upper=False).squeeze(-1)
    logp=-.5*z.square().sum(-1)-L.diagonal(dim1=-2,dim2=-1).log().sum(-1)-1.5*math.log(2*math.pi)
    return (logp.softmax(-1),ym+(beta*z).sum(-1),s),-(logp.logsumexp(1)-math.log(logp.shape[1]))
def blind(params):
    xm,L,m,beta,s=params
    return torch.full_like(m,1/m.shape[1]),m,(s.square()+beta.square().sum(-1)).sqrt()
def crps(dist,y):
    w,m,s=dist
    z=(y.log()[:,None]-m)/s
    e=(m+.5*s.square()).exp()
    scale=(s[:,:,None].square()+s[:,None,:].square()).sqrt()
    part=e[:,:,None]*torch.special.ndtr((m[:,None,:]-m[:,:,None]-s[:,:,None].square())/scale)
    emin=2*(w[:,:,None]*w[:,None,:]*part).sum((1,2))
    return (w*(y[:,None]*(2*torch.special.ndtr(z)-1)-2*e*torch.special.ndtr(z-s))).sum(-1)+emin
def bh_loss(d,y):
    w,m,s=d
    logp=torch.logsumexp(w.clamp_min(1e-30).log()-s.log()-.5*((y.log()[:,None]-m)/s).square(),1)
    return crps(d,y)/3.104-.08*logp

