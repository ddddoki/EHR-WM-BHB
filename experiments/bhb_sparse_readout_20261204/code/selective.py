"""Moment transport for the scheduled-report task; the reference sees only blind histories."""
import torch
from torch import nn

def transport_joint(joint,reference_mean,reference_sd):
    w,xm,L,m,beta,sd=joint
    if reference_mean.shape!=sd.shape or reference_sd.shape!=sd.shape:
        raise ValueError('Supply one blind log mean and standard deviation per row')
    if not (torch.isfinite(reference_mean).all() and torch.isfinite(reference_sd).all()):
        raise ValueError('The blind reference must be finite')
    w_norm=w/w.sum(1,keepdim=True)
    mu=(w_norm*m).sum(1)
    var=sd.square()+beta.square().sum(1)+(w_norm*(m-mu[:,None]).square()).sum(1)
    if (reference_sd<=0).any() or (var<=0).any():raise ValueError('Need positive predictive scales')
    scale=reference_sd/var.sqrt()
    center=reference_mean[:,None]+scale[:,None]*(m-mu[:,None])
    return w,xm,L,center,beta*scale[:,None],sd*scale

class SelectiveBHBForecaster(nn.Module):
    """Apply the learned sparse readout in A, and the blind reference in B.

    reference gives (mean, sd) on the natural-log BHB scale at the query time.
    The archive's NCDSSM adapter supplies those statistics from blind histories.
    """
    def __init__(self,frozen_backbone,sparse_readout):
        super().__init__();self.base=frozen_backbone.eval().requires_grad_(False)
        self.sparse=sparse_readout.eval().requires_grad_(False)
    @torch.no_grad()
    def forward(self,batch,task,reference=None):
        self.base.eval()
        h,meta,n=self.base.encode(batch)
        raw=self.base.joint(h[:,0],meta,n,batch['q'])
        dtype=self.sparse.history_coef.dtype;p=tuple(v.to(dtype) for v in raw)
        if task=='A':
            corrected=self.sparse(p,batch['x'],batch['group'],batch['q'],False)
        elif task=='B':
            if reference is None:raise ValueError('B requires a blind NCDSSM forecast')
            m,s=(torch.as_tensor(v,device=p[0].device,dtype=dtype) for v in reference)
            corrected=transport_joint(p,m,s)
        else:raise ValueError(task)
        return raw,corrected

