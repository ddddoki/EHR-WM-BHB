import math,sys
import torch
from torch import nn
from torch.nn import functional as F
from cohort import HERE,PRIVATE
sys.path[:0]=[str(PRIVATE/'GraFITi'),str(HERE.parents[2]/'模型代码/third_party/NCDSSM/src'),str(HERE.parent/'bhb_sparse_six_20261130_v1')]
from grafiti.grafiti_layers import grafiti_
from models import External

def vector(values,like):
    return like.new_tensor(values)

class GRUD(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=External('B1',32,[0.]*5,[1.]*5)
    def forward(self,t,x,m,rows):
        core=self.core; b=len(rows)
        last=x.new_zeros(b,5);stamp=x.new_full((b,5),-72); hidden=x.new_zeros(b,32)
        for k in range(t.shape[1]):
            age=(t[:,k,None]-stamp).clamp_min(0).log1p()
            h=hidden*(-core.dh(age).relu()).exp()
            imputed=last*(-F.softplus(core.dx)*age).exp()
            v=torch.where(m[:,k].bool(),x[:,k],imputed)
            h=core.cell(torch.cat((v,m[:,k],age),-1),h)
            hidden=torch.where(m[:,k].any(-1,keepdim=True),h,hidden)
            last=torch.where(m[:,k].bool(),x[:,k],last)
            stamp=torch.where(m[:,k].bool(),t[:,k,None],stamp)
        query=vector([r['t'] for r in rows],x)[:,None]
        age=(query-stamp).clamp_min(0).log1p()
        horizon=vector([r['t']-r['c'] for r in rows],x)[:,None]/12
        pred=core.read(torch.cat((hidden*(-core.dh(age).relu()).exp(),age,horizon),-1))
        return pred[:,1],pred[:,6].clamp(-3,1.8).exp(),0.

class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=grafiti_(dim=5,nkernel=32,n_layers=2,attn_head=4,device='cpu')
    def forward(self,t,x,m,rows):
        target=vector([r['t'] for r in rows],t)[:,None]
        t=torch.cat((t,target),1);x=F.pad(x,(0,0,0,1));m=F.pad(m,(0,0,0,1))
        q=torch.zeros_like(m);q[:,-1,1]=1
        y=self.core(t/12,x,m,q)[:,-1,1]
        return y,None,0.

class MTGP(nn.Module):
    def __init__(self):
        super().__init__()
        self.factor=nn.Parameter(torch.eye(5)+.05*torch.ones(5,5))
        self.bias=nn.Parameter(torch.zeros(5))
        self.raw_noise=nn.Parameter(torch.full((5,),-1.))
        self.log_length=nn.Parameter(torch.tensor(2.))
    def forward(self,t,x,m,rows):
        batch=len(rows)
        entries=[torch.nonzero(a,as_tuple=True) for a in m]
        n=max(1,max(len(j) for k,j in entries))
        time=t.new_zeros(batch,n); j=torch.zeros((batch,n),device=t.device,dtype=torch.long)
        valid=t.new_zeros(batch,n); obs=t.new_zeros(batch,n)
        for i,(ki,ji) in enumerate(entries):
            sl=slice(0,len(ji));j[i,sl]=ji;time[i,sl]=t[i,ki]
            valid[i,sl]=1;obs[i,sl]=x[i,ki,ji]
        B=self.factor@self.factor.T
        length=self.log_length.clamp(-1,5).exp()
        # Exponential time kernel; within-patient task covariance plus per-channel measurement noise.
        K=B[j[:,:,None],j[:,None,:]]*(-(time[:,:,None]-time[:,None,:]).abs()/length).exp()
        K=K*valid[:,:,None]*valid[:,None,:]+torch.diag_embed(self.raw_noise.exp()[j]+.002)
        query=vector([r['t'] for r in rows],t)
        cross=B[1,j]*(-(time-query[:,None]).abs()/length).exp()*valid
        chol=torch.linalg.cholesky(K)
        alpha=torch.cholesky_solve(cross[:,:,None],chol).squeeze(-1)
        mean=self.bias[1]+(alpha*(obs-self.bias[j])*valid).sum(-1)
        variance=B[1,1]+self.raw_noise[1].exp()+.002-(alpha*cross).sum(-1)
        return mean,variance.clamp_min(.001).sqrt(),0.

class NCD(nn.Module):
    def __init__(self):
        super().__init__()
        self.ext=External('B2',32,[0.]*5,[1.]*5)
    def forward(self,t,x,m,rows):
        # Preserve the official filtering / propagation and the project's recognition and emission heads.
        core=self.ext.core;base=core.base_ssm
        means=[];scales=[];reg=[]
        for i,r in enumerate(rows):
            used=m[i].any(-1)
            ti=t[i,used]; xv=x[i,used]; mv=m[i,used]
            start=ti[0].item() if len(ti) else r['c']
            ti=(ti-start)/12
            if not len(ti):
                ti=t.new_zeros(1);xv=x.new_zeros(1,5);mv=x.new_zeros(1,5)
            yy=xv[None];mm=mv[None]
            a=core.aux_inference_net(yy,mm,deterministic=True)[0][0]
            mu,L=base.filter(a,mm,ti)['last_filtered_dist']
            mu,L,_=base.predict_step(mu,L,base.dynamics,float(ti[-1]),(r['t']-start)/12,.25,'euler')
            h=base.H[1]
            means.append(mu[0]@h)
            scales.append(((h@L[0]).square().sum()+base.R[1,1]+core.y_emission_net(mu).variance[0,1]).sqrt())
            if self.training and len(xv) and mv.any():reg.append(-core(yy,mm,ti)['elbo'].mean()/mm.sum())
        return torch.stack(means),torch.stack(scales),.02*torch.stack(reg).mean() if reg else 0.

