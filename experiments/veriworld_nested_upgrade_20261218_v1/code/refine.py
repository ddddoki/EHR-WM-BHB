"""Exploratory inner calibration of the GP contribution to a smooth support gate."""
from cutoff import *
from cutoff import models

def adapt(train,test):
    x=combine(train);w=x['wt']/x['wt'].sum();d=x['delta']
    wt=test['wt']/test['wt'].sum()
    b=td(H)/100
    main,coef,stats=models(train,test)
    mass=main['mass']
    dp=d.clamp_min(0)
    rho=(w@dp).square()/(w@dp.square()).clamp_min(1e-12)
    mid=torch.exp(-.5*((b-rho)/.115).square())
    # Concentrate corrections close to the transition. Use one function for all budgets.
    z=local(x);te=local(test); rank=lambda u:ranks(u,wt)
    g=rank(te['gp'])
    assert torch.allclose(g,rank(test['mt']))
    def corrected(estimate):
        return mass+mid[:,None].square()*(rank(estimate)-g)
    def adjustment(keys,pen=4.):
        cols=keys.split()
        y=d-z['gp']
        A=vec(z,cols);B=vec(te,cols)
        fit=linefit(A,y,w,pen)
        return te['gp']+fit[0]+B@fit[1:]
    def gradient_residual(keys):
        # Orthogonalise features against the training GP score before adjusting.
        cols=keys.split()
        A=vec(z,cols);B=vec(te,cols)
        u=z['gp']-w@z['gp']; v=te['gp']-w@z['gp']
        slopes=((w*u)@A)/(w@u.square()).clamp_min(1.e-9)
        return te['gp']+ridge(A-u[:,None]*slopes,d-z['gp'],w,B-v[:,None]*slopes,4.)
    kinetics='ps tim lag ratio age sparse delay'
    behavior='iqr med confidence var r2 spread v m'
    clinic='glu gap bc known risk entropy'
    allcols=kinetics+' '+behavior+' '+clinic
    candidates={}
    candidates['mass']=mass
    candidates['adaptive']=corrected(gradient_residual(kinetics+' '+behavior))
    candidates['innovation']=corrected(adjustment(kinetics))
    candidates['reliability']=corrected(adjustment(behavior))
    candidates['metabolic']=corrected(adjustment(clinic))
    candidates['joint']=corrected(adjustment(allcols))
    candidates['orthogonal']=corrected(gradient_residual(allcols))
    # Sensitivity analyses. Perturb the GP score by uncertainty, freshness or
    # signed predicted gain. The fixed exponent corresponds to geometric shrinkage.
    gp=te['gp'].clamp_min(1.e-9)
    def geometric(v):
        return corrected(gp.pow(.8)*v.clamp_min(1.e-9).pow(.2))
    candidates['uncertainty']=geometric(te['iqr'])
    candidates['evidence']=geometric(te['v'])
    candidates['disagreement']=geometric(te['confidence'])
    candidates['panel_time']=geometric(te['novelty'])
    candidates['report_time']=geometric(1/(2.-te['tim']))
    candidates['conditional']=geometric(te['r2'])
    candidates['ratio_time']=geometric(te['ratio'])
    candidates['simulated']=geometric(te['shrink'])
    candidates['gap']=geometric(te['innovation'])
    # Quantify sensitivity to the transition width without rounding scores.
    support=main['profile'] # only used as an alternative clinical trajectory ranking
    candidates['time_prior']=main['mass_smooth']
    candidates['profile']=main['profile']
    return candidates,coef,stats
stack_predictions=adapt

