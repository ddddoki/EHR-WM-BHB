"""Numerical checks with known truth for the new joint head and its estimate of V."""
import json,math,os,sys
from pathlib import Path
import numpy as np,torch
from scipy.special import ndtr
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
from network import blind,conditional,crps
from evaluate_gpu import vpanel
from score_round import score_dist,condition,compress,ROOT,OUT
def main():
    os.chdir(ROOT.resolve());B=3
    p=dict(xm=np.zeros((B,1,3)),L=np.tile(np.eye(3),(B,1,1,1)),ym=np.zeros((B,1)),
           beta=np.tile([[[.8,0,0]]],(B,1,1)),s=np.full((B,1),.6))
    panel=np.full((B,3),.7);y=np.array([.25,1.,3.])
    a,b=condition(p,panel);np.testing.assert_allclose(b[1],.56)
    val=score_dist(b,y);m=.56;s=.6;z=(np.log(y)-m)/s
    exact=y*(2*ndtr(z)-1)-2*np.exp(m+s*s/2)*(ndtr(z-s)+ndtr(s/np.sqrt(2))-1)
    np.testing.assert_allclose(val['crps'],exact,atol=3e-10)
    np.testing.assert_allclose(val['median'],np.exp(.56),rtol=2e-9)
    np.testing.assert_allclose(val['prob'],1-ndtr((math.log(3)-.56)/.6))
    gpu=lambda pp:tuple(torch.as_tensor(pp[k],dtype=torch.float64,device='cuda') for k in ('xm','L','ym','beta','s'))
    x=torch.as_tensor(panel,device='cuda');pr=gpu(p)
    pred,_=conditional(pr,x);np.testing.assert_allclose(crps(pred,torch.as_tensor(y,device='cuda')).cpu().numpy(),exact)
    v,_=vpanel(pr,x,1409,4096)
    gain=2*math.exp(.5)*(ndtr(1/math.sqrt(2))-ndtr(.6/math.sqrt(2)))
    assert abs(float(v.mean())-gain)<.005
    p['beta']*=0
    zero,_=vpanel(gpu(p),x,1409,4096);assert abs(float(zero.abs().max()))<1e-11
    comp=compress(p)
    for k in p:np.testing.assert_allclose(p[k],comp[k],atol=1e-12)
    report=dict(analytic_V=gain,estimated_V=float(v.mean()),uninformative_abs_V=float(zero.abs().max()),
                max_closed_form_crps_error=float(abs(exact-val['crps']).max()),known_conditional_logmean=.56,
                known_conditional_logsd=.6,normalization='CPU and GPU, double precision')
    Path('analytic_check.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()

