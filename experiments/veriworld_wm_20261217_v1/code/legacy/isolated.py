"""Isolated functions extracted by prepare.py from original BHB operations."""
import math
from pathlib import Path
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from ncdssm.models import NCDSSMNL
from ncdssm.models.components import GaussianOutput, AuxInferenceModel
from collections import Counter
from scipy.special import ndtr
from scipy.linalg import cho_factor,cho_solve
PRIVATE=Path('.')
SEED=1204
EPOCHS=8
BATCH=16
def make(kind):return {'GRU-D':GRUD,'MTGP':MTGP,'NCDSSM-NL':NCD}[kind]()
class External(nn.Module):
    def __init__(self,group,width,loc,scale):
        super().__init__()
        self.group=group
        self.register_buffer('loc',torch.tensor(loc))
        self.register_buffer('scale',torch.tensor(scale))
        if group=='B1':
            self.cell=nn.GRUCell(15,width)
            self.dx=nn.Parameter(torch.zeros(5))
            self.dh=nn.Linear(5,width)
            self.read=nn.Sequential(nn.Linear(width+6,width),nn.Tanh(),nn.Linear(width,10))
        else:
            aux=AuxInferenceModel(nn.Identity(),GaussianOutput(nn.Identity(),5,use_tied_cov=True,sigma=.2,scale_function='softplus'),5)
            emission=GaussianOutput(nn.Identity(),5,use_tied_cov=True,use_independent=False,sigma=.2,scale_function='softplus')
            drift=nn.Sequential(nn.Linear(5,24),nn.Tanh(),nn.Linear(24,5),nn.Tanh())
            nn.init.zeros_(drift[2].weight)
            nn.init.zeros_(drift[2].bias)
            self.core=NCDSSMNL(aux,emission,aux_dim=5,z_dim=5,y_dim=5,u_dim=0,f=drift,H=torch.eye(5),sporadic=True,integration_method='euler',integration_step_size=.25)

def raw_batch(rows,mu,sd):
    size=max(1,max(len(r['seq']) for r in rows))
    t=np.zeros((len(rows),size)); x=np.zeros((len(rows),size,5)); m=np.zeros_like(x)
    for i,r in enumerate(rows):
        for k,(stamp,vals) in enumerate(r['seq']):
            t[i,k]=stamp
            for j,v in enumerate(vals):
                if v is not None:
                    x[i,k,j]=(v-mu[j])/sd[j];m[i,k,j]=1
    return tuple(torch.tensor(a,dtype=torch.float32) for a in (t,x,m))

def fit_weights(rows):
    # Equal patients, then windows, then target records, then visibility variants.
    key=lambda r:(r['pid'],r['win'],r['target'])
    copies=Counter(map(key,rows))
    wins=Counter((p,w) for p,w,_ in copies)
    pats=Counter(p for p,w in wins)
    return np.array([1/(pats[r['pid']]*wins[r['pid'],r['win']]*copies[key(r)]) for r in rows])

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


def evaluate(model,rows,mu,sd,device):
    model.eval();out=[]
    for i in range(0,len(rows),BATCH):
        sub=rows[i:i+BATCH]
        tensors=[v.to(device) for v in raw_batch(sub,mu,sd)]
        # NCDSSM linearizes dynamics using autograd even in inference.
        with torch.set_grad_enabled(isinstance(model,NCD)):
            y,scale,_=model(*tensors,sub)
        mean=y.detach().cpu().numpy()*sd[1]+mu[1]
        std=scale.detach().cpu().numpy()*sd[1] if scale is not None else np.zeros_like(mean)
        out.extend(zip(mean.tolist(),std.tolist()))
    return np.array(out)
def fit(kind,task,rows,mu,sd,device,tag):
    torch.manual_seed(SEED)
    model=make(kind).to(device)
    if kind=='HealthArc':
        groups=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('encoder.')],'lr':.00015},{'params':[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('encoder.')],'lr':.0003}]
        opt=torch.optim.AdamW(groups,weight_decay=.0001)
    else:opt=torch.optim.AdamW(model.parameters(),lr=.003 if kind!='NCDSSM-NL' else .002,weight_decay=.0001)
    w=fit_weights(rows);w=w/w.mean()
    rng=np.random.default_rng(SEED)
    for epoch in range(1 if kind=='HealthArc' else EPOCHS):
        model.train();loss_sum=0.
        ix=rng.permutation(len(rows))
        batchsize=8 if kind=='HealthArc' else BATCH
        for start in range(0,len(ix),batchsize):
            idx=ix[start:start+batchsize];sub=[rows[k] for k in idx]
            ts=[v.to(device) for v in raw_batch(sub,mu,sd)]
            yhat,s,reg=model(*ts,sub)
            y=yhat.new_tensor([(math.log(r['y'])-mu[1])/sd[1] for r in sub])
            obj=(y-yhat).square() if s is None else (.5*((y-yhat)/s).square()+s.log())
            if kind=='HealthArc':obj=torch.nn.functional.smooth_l1_loss(yhat,y,reduction='none')+reg;reg=0.
            loss=(obj*obj.new_tensor(w[idx])).mean()+reg
            if not torch.isfinite(loss):raise ValueError('Nonfinite training objective')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            loss_sum+=loss.item()*len(sub)
        print(kind,task,tag,epoch+1,round(loss_sum/len(rows),4),flush=True)
    if tag=='all':
        save_state={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad} if kind=='HealthArc' else model.state_dict()
        torch.save({'state':save_state,'mu':mu.tolist(),'sd':sd.tolist(),'seed':SEED},PRIVATE/(kind+'-'+task+'.pt'))
    return model

def scores(pred,rows,resids):
    for (m,s),r in zip(pred,rows):
        y=r['y']
        if resids is None:
            z=(np.log(y)-m)/s
            score=y*(2*ndtr(z)-1)-2*np.exp(m+.5*s*s)*(ndtr(z-s)+ndtr(s/np.sqrt(2))-1)
            q=np.exp(m+np.array([-1.644854,0,1.644854])*s)
        else:
            e,w=resids;draws=np.exp(m+e);cw=w.cumsum()
            score=w@abs(draws-y)-np.sum(w*draws*(2*cw-w-1))
            q=draws[np.minimum(len(w)-1,np.searchsorted(cw,[.05,.5,.95]))]
        r.update(crps=float(score),mae=abs(float(q[1])-y),coverage=float(q[0]<=y<=q[2]),width=float(q[2]-q[0]))
        assert np.isfinite(score) and score>=-1e-6

def gp_joint(ck):
    state={k:v.double().numpy() for k,v in ck['state'].items()}
    B=state['factor']@state['factor'].T;noise=np.exp(state['raw_noise'])+.002
    length=np.exp(np.clip(state['log_length'].item(),-1,5));mu=np.array(ck['mu']);sd=np.array(ck['sd']);j=np.array([2,3,4,1])
    def query(r):
        times=np.array([r['ps']]*3+[r['t']]);ent=[(t,i,x) for t,vs in r['seq'] for i,x in enumerate(vs) if x is not None]
        C=B[np.ix_(j,j)]*np.exp(-abs(times[:,None]-times[None])/length)+np.diag(noise[j]);m=state['bias'][j].copy()
        if ent:
            t,i,x=map(np.array,zip(*ent));i=i.astype(int)
            L=cho_factor(B[np.ix_(i,i)]*np.exp(-abs(t[:,None]-t[None])/length)+np.diag(noise[i]),lower=True)
            cross=B[np.ix_(i,j)]*np.exp(-abs(t[:,None]-times[None])/length)
            sol=cho_solve(L,cross);m+=sol.T@((x-mu[i])/sd[i]-state['bias'][i]);C-=cross.T@sol
        return mu[j]+sd[j]*m,C*sd[j,None]*sd[None,j]
    return query

def report_value(row,gp):
    mean,cov=gp(row);v=cov[3,3];cond=v-cov[3,:3]@np.linalg.solve(cov[:3,:3],cov[:3,3])
    return 2*np.exp(mean[3]+.5*v)*(ndtr(-np.sqrt(cond/2))-ndtr(-np.sqrt(v/2)))



