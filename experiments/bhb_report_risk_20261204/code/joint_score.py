"""Four-dimensional joint energy with paired randomized Sobol draws and analytic control."""
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from risk_readout import MIX

def common_draws(power=14,repeats=8):
    samples=[]
    for i in range(repeats):
        u=qmc.Sobol(14,scramble=True,seed=242160+i).random_base2(power)
        for offset in (0,7):
            sl=slice(offset+1,offset+5)
            u[:,sl]=ndtri(u[:,sl].clip(1e-12,1-1e-12))
        samples.append((u[:,:7],u[:,7:]))
    return samples

def simulate(raw,extra,i,u,log_bhb_sd):
    w=raw['pi'][i]
    j=np.searchsorted(np.cumsum(w/w.sum()),u[:,0]).clip(0,len(w)-1)
    z=u[:,1:4]
    panel=raw['xm'][i,j]+np.einsum('ni,ji->nj',z,raw['L'][i])
    base=raw['m'][i,j]+np.einsum('ni,i->n',z,raw['beta'][i])+raw['sd'][i]*u[:,4]
    a=extra['loc'][i]+np.einsum('ni,i->n',panel,extra['direction'][i])
    c=float(extra['cuts'])
    state=(u[:,6]>ndtr(-c-a)).astype(int)+(u[:,6]>ndtr(c-a)).astype(int)
    specialist=extra['centers'][i,state]+extra['scales'][i,state]*u[:,4]
    mix=np.where(u[:,5]<MIX,specialist,base)
    return panel,base/log_bhb_sd,mix/log_bhb_sd

def delta_energy(raw,extra,y,panel,sd,draws):
    old=np.empty((len(draws),len(y)))
    diff=np.empty_like(old)
    for k,(u,v) in enumerate(draws):
        for i,label in enumerate(y):
            x,a,b=simulate(raw,extra,i,u,sd)
            z,c,d=simulate(raw,extra,i,v,sd)
            actual=np.log(label)/sd
            distance=np.square(x-panel[i]).sum(1)
            between=np.square(x-z).sum(1)
            old_score=np.sqrt(distance+(a-actual)**2)-.5*np.sqrt(between+(a-c)**2)
            new_score=np.sqrt(distance+(b-actual)**2)-.5*np.sqrt(between+(b-d)**2)
            old[k,i]=old_score.mean()
            diff[k,i]=(new_score-old_score).mean()
    return old,diff
