"""Regression checks for report availability, common panel innovations and independent units."""
from pathlib import Path
import sys
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_sparse_routing5_20261204'))
from model import arms
from risk_readout import ReportRiskReadout
from anchored_readout import AnchoredReportReadout

def main():
    torch.manual_seed(9)
    torch.set_default_dtype(torch.float64)
    n=6
    pi=torch.randn(n,4).softmax(1)
    xm=torch.randn(n,4,3)
    A=torch.randn(n,3,3)
    L=torch.linalg.cholesky(A@A.transpose(1,2)+torch.eye(3))
    joint=(pi,xm,L,torch.randn(n,4),torch.randn(n,3)*.15,torch.linspace(.5,1.,n))
    q=torch.rand(n,3)
    sd=[.7,1.,7.,9.,5.]
    anchor=AnchoredReportReadout(sd)
    panel=torch.randn(n,3)
    ob,or_,_=arms(joint,panel)
    identity=anchor(joint,q)
    for a,b in zip(identity,joint):
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    with torch.no_grad():anchor.coefficients.copy_(torch.tensor([.35,-.1]))
    updated=anchor(joint,q)
    nb,nr,_=arms(updated,panel)
    for a,b in zip(nb,ob):torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    assert torch.equal(or_[0],nr[0]) and (or_[1]-nr[1]).abs().max()>1e-3
    head=ReportRiskReadout(sd)
    x=torch.zeros(n,2,4)
    params=head.parameters_for(x,q)
    marginal,_,_=head.marginal(params,joint)
    # Reconstruct the well-defined blind arm by integrating the observed-report gate.
    normal=torch.distributions.Normal(0.,1.)
    u=torch.quasirandom.SobolEngine(4,scramble=True,seed=5903).draw_base2(16).double()
    k=torch.searchsorted(pi.cumsum(1).contiguous(),u[:,0].repeat(n,1).contiguous()).clamp_max(3)
    z=normal.icdf(u[:,1:].clamp(1e-12,1-1e-12))
    panels=xm.gather(1,k[:,:,None].expand(-1,-1,3))+torch.einsum('njk,tk->ntj',L,z)
    loc,beta,c,_,_=params
    v=loc[:,None]+(panels*beta[:,None]).sum(-1)
    manual=head.state_weights(v,torch.ones_like(v),c).mean(1)
    torch.testing.assert_close(marginal,manual,atol=2e-4,rtol=0)
    print('Replicated zero-update identity, fixed blind marginals, branch posterior and integrated gate.')
if __name__=='__main__':main()
