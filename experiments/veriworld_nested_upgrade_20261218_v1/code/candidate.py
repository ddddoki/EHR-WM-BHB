"""Isolated refit of the exploratory 'joint' policy, for a fresh set of pre-read features.
The selector never consumes any test draw or test panel. Ranks use weighted empirical midpoints.
"""
import torch
from policy import combine, ranks, ridge, vec, _positive_median, td, H, X1
from cutoff import local

def fit_score(x,z,budgets):
    if set(z).intersection({'delta','A','blind','read','panel','y'}):
        raise ValueError("Held-out inputs must be pre-disclosure features only")
    w=x['wt']/x['wt'].sum()
    wt=z['wt']/z['wt'].sum()
    d=x['delta']
    positive=d.clamp_min(0.)
    rho=(w@positive).square()/(w@positive.square()).clamp_min(1e-12)
    b=budgets
    if not torch.all((b>0)&(b<1)):raise ValueError("Budgets must be in (0,1)")
    m=torch.exp(-.5*((b-rho)/.115).square())
    p=torch.sigmoid((b-rho)/.12)
    a,t=local(x),local(z)
    def lin(u,v,names,target,penalty):
        keys=names.split() if isinstance(names,str) else names
        return ridge(vec(u,keys),target,w,vec(v,keys),penalty)
    core='tim lag h l ps ratio prop innovation novelty gp loggp sparse age delay known v m logv shrink confidence var r2 iqr med'
    align=lin(a,t,core,d,2.)
    wide=lin(a,t,core+' glu gap bc risk entropy',d,2.)
    offset=lin(a,t,core,d-.5*x['V'],2.)+.5*z['V']
    prior=lin(x,z,X1,d-x['V'],10.)+z['V']
    tau=_positive_median(x['ell'],w)
    vm=_positive_median(x['V'],w)
    mi=_positive_median(x['MI'],w)
    def encode(u):
        v=torch.log1p(u['V']/vm)
        h=1/(1+u['ell']/tau)
        return dict(u,h=h,t=torch.log1p(u['ell']),l=torch.log1p(u['lag']),
                    v=v,mi=torch.log1p(u['MI'].clamp_min(0)/mi),vh=v*h,
                    ageint=h*torch.log1p(u['stale']),mtlog=u['mt'].clamp_min(1e-12).log())
    cross=lin(encode(x),encode(z),'h t l pt lnn ageint freshness v mi vh mtlog mt conf disp explain bridge6',d,2.)
    features='ps tim lag ratio age sparse delay iqr med confidence var r2 spread v m glu gap bc known risk entropy'
    adjusted=t['gp']+lin(a,t,features,d-a['gp'],4.)
    r=lambda v:ranks(v,wt)
    small=(r(align)+r(offset)+r(prior)+r(cross))/4
    large=(r(wide)+r(cross)+r(z['prop'])+r(-z['ell']))/4
    outside=(1-p[:,None])*small+p[:,None]*large
    gate=m[:,None]
    raw=r(t['gp'])
    score=gate*raw+(1-gate)*outside+gate.square()*(r(adjusted)-raw)
    # The same three convex components are used over the entire budget range.
    equivalent=(1-gate)*outside+gate*(1-gate)*raw+gate.square()*r(adjusted)
    torch.testing.assert_close(score,equivalent)
    return score,torch.stack([1-m,m*(1-m),m.square()]),p,rho
def stack_predictions(train,test):
    score,coeff,p,rho=fit_score(combine(train),test,td(H)/100)
    return dict(adaptive=score),coeff,torch.stack([p,rho.expand_as(p)])

