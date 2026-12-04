"""Learn two report correlations while holding every branch's blind marginal fixed."""
import torch
from torch import nn
from torch.nn import functional as F

class AnchoredReportReadout(nn.Module):
    def __init__(self,lab_sd):
        super().__init__()
        na,cl,co2=map(float,lab_sd[2:5])
        self.register_buffer('contrasts',torch.tensor([[na,-cl,-co2],[0.,0.,-co2]],dtype=torch.float64))
        self.coefficients=nn.Parameter(torch.zeros(2,dtype=torch.float64))

    def forward(self,joint,q):
        w,xm,L,m,b,s=(v.to(dtype=self.coefficients.dtype) for v in joint)
        if (s<=0).any() or not torch.isfinite(s).all():
            raise ValueError('Expected positive conditional standard deviations')
        # In whitened panel coordinates, each unit direction measures a one-SD
        # innovation in anion gap or in negative bicarbonate within that branch.
        contrasts=F.normalize(torch.einsum('nij,ki->nkj',L,self.contrasts),dim=2)
        gap=(q[:,0]-q[:,1]).clamp_min(0).to(dtype=b.dtype)
        innovation=(contrasts*self.coefficients[None,:,None]).sum(1)*torch.exp(-gap[:,None])
        unconstrained=b/s[:,None]+innovation
        blind_sd=(s.square()+b.square().sum(1)).sqrt()
        conditional_sd=blind_sd/(1+unconstrained.square().sum(1)).sqrt()
        beta=unconstrained*conditional_sd[:,None]
        return w,xm,L,m,beta,conditional_sd
