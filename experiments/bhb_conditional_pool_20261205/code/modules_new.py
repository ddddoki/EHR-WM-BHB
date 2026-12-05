"""Modifications to the frozen BHB marginal, report update and panel distribution."""
import math
import torch
from torch import nn


def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-10)


def whiten(L,x):
    return torch.linalg.solve_triangular(L,x.transpose(1,2),upper=False).transpose(1,2)


def geometry(source):
    w,x,L,m,b,s=source
    w=w/w.sum(1,keepdim=True)
    center=(w[:,:,None]*x).sum(1)
    offsets=whiten(L,x-center[:,None])
    direction=unit(offsets[:,-1]-offsets[:,0])
    vectors=torch.cat((offsets,unit(b)[:,None]),1)
    _,sv,vt=torch.linalg.svd(vectors,full_matrices=False)
    # Use the sign-free projector so different SVD orientation choices are equivalent.
    axis=vt[:,-1]
    null=axis[:,:,None]*axis[:,None,:]*(sv[:,-1]<1e-8*sv[:,0].clamp_min(1))[:,None,None]
    return center,offsets,direction,null


def six_joint(source,features,geom,magnitude,threshold,calibration,level):
    w,x,L,m,b,s=source
    w=w/w.sum(1,keepdim=True)
    center,offsets,direction,null=geom
    one,short,sparse,_,_=features["context"].T
    total=(b.square().sum(1)+s.square()).sqrt()
    amp=(.55*(magnitude[0]+magnitude[1]*short).tanh()).exp()
    ratio=(b/s[:,None])[:,None,:].expand_as(x)*amp[:,None,None]
    if level>=4:
        location=((m-math.log(3))/total[:,None]).tanh()
        step=.35*(threshold[0]+threshold[1]*location+threshold[2]*short[:,None]).tanh()
        ratio=ratio+step[:,:,None]*direction[:,None]
    noise=total[:,None]/(1+ratio.square().sum(-1)).sqrt()
    beta=noise[:,:,None]*ratio
    if level>=5:
        # T leaves informative coordinates unchanged. A shear can explain panel noise using them.
        a=calibration
        eye=torch.eye(3,device=x.device,dtype=x.dtype)
        fresh=features["fresh"]
        latest=whiten(L,(features["latest"]-center).clamp(-4,4)[:,None]*fresh[:,None])[:,0]
        shift=(null@(.7*a[:3].tanh()+.8*a[3].tanh()*latest).unsqueeze(-1)).squeeze(-1)
        scale=(.65*(a[4]+a[5]*sparse).tanh()).exp()
        shear=(null@(.55*a[6:].tanh().view(3,3)))@(eye-null)
        T=eye+(scale-1)[:,None,None]*null+shear
        basis=L@T
        tri=torch.linalg.cholesky(basis@basis.transpose(1,2))
        x=center[:,None]+(offsets@T.transpose(1,2)+shift[:,None])@L.transpose(1,2)
        beta=whiten(tri,beta@basis.transpose(1,2))
        L=tri
    return w,x,L,m,beta,noise


def condition(joint,panel):
    w,x,L,m,b,s=joint
    z=whiten(L,panel[:,None]-x)
    joint_logit=w.clamp_min(1e-30).log()-.5*z.square().sum(2)
    nll=L.diagonal(dim1=-2,dim2=-1).log().sum(1)-torch.logsumexp(joint_logit,1)
    return (joint_logit.softmax(1),m+(b*z).sum(2),s),nll


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.magnitude=nn.Parameter(torch.zeros(2,dtype=torch.float64))
        self.threshold=nn.Parameter(torch.zeros(3,dtype=torch.float64))
        self.calibration=nn.Parameter(torch.zeros(15,dtype=torch.float64))

    def forward(self,d,level):
        return six_joint(d["source"],d["features"],d["geom"],self.magnitude,self.threshold,self.calibration,level)


def sample(j,grid,logsd):
    w,x,L,m,b,s=j
    u,z=grid[:,0],grid[:,1:]
    ix=(u[None,:,None]>w.cumsum(1)[:,None]).sum(2).clamp_max(w.shape[1]-1)
    ix3=ix[:,:,None].expand(-1,-1,3)
    panels=x.gather(1,ix3)+z[:,:3][None]@L.transpose(1,2)
    bhb=m.gather(1,ix)+(b.gather(1,ix3)*z[None,:,:3]).sum(2)+s.gather(1,ix)*z[:,3]
    return torch.cat((panels,(bhb/logsd)[:,:,None]),2)


def energy(j,grid,panel,y,logsd):
    a=sample(j,grid[:,:5],logsd)
    b=sample(j,grid[:,5:],logsd)
    observed=torch.cat((panel,(y.log()/logsd)[:,None]),1)[:,None]
    return .5*((a-observed).norm(dim=2)+(b-observed).norm(dim=2)-(a-b).norm(dim=2)).mean(1)


def moments(law):
    w,m,s=law
    w=w/w.sum(1,keepdim=True)
    loc=(w*m).sum(1)
    return loc,(w*((m-loc[:,None]).square()+s.square())).sum(1).clamp_min(1e-8).sqrt()


def prior_bank(raw,y,sparse,w):
    loc,sd=moments(raw)
    residual=((y.log()-loc)/sd).clamp(-4,4)
    order=residual.argsort()
    levels=(torch.arange(7,device=w.device,dtype=w.dtype)+.5)/7
    banks=[]
    for group in (0,1):
        local=w*(sparse==group)
        weights=(local+(40/267)*w)
        cum=weights[order].cumsum(0)/weights.sum()
        banks.append(residual[order[torch.searchsorted(cum,levels).clamp_max(len(order)-1)]])
    return torch.stack(banks)


def blind_pool(parent,raw,sparse,bank):
    loc,sd=moments(raw)
    kernel=(.32*sd).clamp(.08,.75)[:,None].expand(-1,7)
    alt=loc[:,None]+.948*sd[:,None]*bank[sparse.long()]
    w,m,s=parent
    return (torch.cat((.8*w/w.sum(1,keepdim=True),torch.ones_like(alt)*(.2/7)),1),
            torch.cat((m,alt),1),torch.cat((s,kernel),1))
