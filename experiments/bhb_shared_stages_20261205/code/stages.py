import math
import torch
from torch import nn


def normalize(w):
    return w/w.sum(1,keepdim=True)


def probability(law):
    w,m,s=law
    return (normalize(w)*torch.special.ndtr((m-math.log(3))/s)).sum(1)


class SharedStages(nn.Module):
    def __init__(self):
        super().__init__()
        self.history_scale=nn.Parameter(torch.zeros((),dtype=torch.float64))
        self.coupling=nn.Parameter(torch.zeros(2,3,dtype=torch.float64))
        self.tail=nn.Parameter(torch.zeros(2,dtype=torch.float64))
        self.register_buffer("panel_shift",torch.zeros(3,dtype=torch.float64))
        self.register_buffer("panel_chol",torch.eye(3,dtype=torch.float64))

    def scale(self,sparse):
        return (.16*self.history_scale.tanh()*(1-sparse)).exp()

    def prior(self,law,sparse,level):
        if level==0:return law
        w,m,s=law;center=(normalize(w)*m).sum(1,keepdim=True)
        r=self.scale(sparse)[:,None]
        return w,m+(m-center)*(r-1),s*r

    @torch.no_grad()
    def fit_panel(self,p,panel,wt):
        w,x,L,*_=p
        z=torch.linalg.solve_triangular(L[:,None],(panel[:,None]-x).unsqueeze(-1),upper=False).squeeze(-1)
        resp=(normalize(w).clamp_min(1e-15).log()-.5*z.square().sum(2)).softmax(1)
        mass=wt[:,None]*resp/wt.sum()
        z=z.clamp(-4,4);mean=(mass[:,:,None]*z).sum((0,1))
        centered=z-mean
        cov=torch.einsum("nk,nki,nkj->ij",mass,centered,centered)
        share=min(.45,1/(1+100*float((wt/wt.sum()).square().sum())))
        self.panel_shift.copy_(share*mean)
        self.panel_chol.copy_(torch.linalg.cholesky((1-share)*torch.eye(3,device=L.device,dtype=L.dtype)+share*cov))

    def joint(self,p,sparse,q,level):
        if level==0:return p
        w,x,L,m,b,s=p
        wnorm=normalize(w);center=(wnorm*m).sum(1,keepdim=True)
        scale=self.scale(sparse);m=m+(m-center)*(scale[:,None]-1);b=b*scale[:,None];s=s*scale
        if level>=2:
            x=x+(L@self.panel_shift)[:,None];L=L@self.panel_chol
        if level>=4:
            gap=(12*(q[:,0]-q[:,1])).clamp_min(0)
            adjust=.48*(self.coupling[0]+(-gap[:,None]/4).exp()*self.coupling[1]).tanh()
            total=(s.square()+b.square().sum(1)).sqrt();ratio=b/s[:,None]+adjust
            s=total/(1+ratio.square().sum(1)).sqrt();b=s[:,None]*ratio
        if level>=5:
            total=(s.square()+b.square().sum(1)).sqrt()
            risk=torch.special.ndtr((m-math.log(3))/total[:,None])
            contrast=risk-(wnorm*risk).sum(1,keepdim=True)
            z=torch.stack((self.tail[0],-self.tail[0],self.tail[1])).tanh()*.45
            x=x+contrast[:,:,None]*(L@z)[:,None]
        return w,x,L,m,b,s


def midrank(reference,weights,v):
    weights=weights/weights.sum()
    return ((v[:,None]>reference).double()+.5*(v[:,None]==reference).double())@weights


def selector(parent,information_rank,fraction):
    return (1-fraction)*parent+fraction*information_rank
