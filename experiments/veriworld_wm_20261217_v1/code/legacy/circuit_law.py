"""Exact sigmoid-mixture marginals, Bayes update, and randomized QMC joint scores."""
import itertools
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,logit,roots_legendre,softmax
from scipy.stats import qmc

nodes,weights=roots_legendre(144);unit=(nodes+1)/2;weight=weights/2
PANEL_SCALE=np.array([7.626295566558838,9.085354804992676,5.55139684677124])

class CircuitLaw:
    def __init__(self,params,pi,mu,sd):
        self.q=len(params);self.states=np.array(list(itertools.product(range(2),repeat=self.q)))
        pi=np.asarray(pi,dtype='d');self.pi=pi/pi.sum();self.mu=mu;self.sd=sd
        a,self.b,logw=np.split(params.astype('d'),3,axis=-1)
        self.a=np.logaddexp(0,a)+1e-6
        self.w=softmax(logw,axis=-1)
        self.prior=self.pi[self.states[:,0]==1].sum()

    def standardized(self,y):
        return (y+np.log(-np.expm1(-y))-self.mu[1])/self.sd[1]

    def cdf(self,y):
        t=self.standardized(np.asarray(y))[...,None,None]
        return (self.w[0]*expit(self.a[0]*t+self.b[0])).sum(-1)

    def posterior(self,panel):
        z=np.asarray(panel)[...,None,None]
        u=z*self.a[1:]+self.b[1:]
        density=(self.w[1:]*self.a[1:]*expit(u)*expit(-u)).sum(-1)
        likelihood=self.pi*np.prod(density[...,np.arange(3)[:,None],self.states[:,1:].T],axis=-2)
        return likelihood[...,self.states[:,0]==1].sum(-1)/likelihood.sum(-1)

    def marginal(self,y,p):
        mix=np.array([1-p,p])
        def f(v):return self.cdf(v)@mix
        def quantile(prob):
            # For a scalar mixture, the true quantile is bracketed by its extreme component quantiles.
            t=(logit(prob)-self.b[0])/self.a[0]
            root=brentq(lambda x:(self.w[0]*expit(x*self.a[0]+self.b[0])).sum(-1)@mix-prob,
                        t.min()-1,t.max()+1,xtol=1e-10)
            return np.logaddexp(0,self.mu[1]+self.sd[1]*root)
        levels=(.05,.10,.25,.50,.75,.90,.95)
        q=np.array([quantile(level) for level in levels])
        def upper(n,wt):
            yy=y+n/(1-n)
            return wt@(((1-f(yy))/(1-n))**2)
        crps=y*(weight@(f(y*unit)**2))+upper(unit,weight)
        prob=1-f(3.);actual=float(y>=3)
        out=dict(crps=crps,mae=abs(q[3]-y),median=q[3],prob=prob,event=actual,brier=(prob-actual)**2)
        wis=.5*out['mae']
        for level,l,h in ((50,2,4),(80,1,5),(90,0,6)):
            lo,hi=q[l],q[h];size=hi-lo
            wis+=.5*(1-level/100)*size+max(lo-y,0)+max(y-hi,0)
            out.update({'coverage'+str(level):float(lo<=y<=hi),'width'+str(level):size,
                        'below'+str(level):float(y<lo),'above'+str(level):float(y>hi)})
        out['wis']=wis/3.5
        return out

    def sample(self,u):
        state=self.states[np.minimum(np.searchsorted(self.pi.cumsum(),u[:,0]),len(self.pi)-1)]
        out=np.empty((len(u),self.q))
        for j in range(self.q):
            c=state[:,j]
            k=(u[:,1+j*2,None]>self.w[j].cumsum(-1)[c]).sum(-1).clip(max=self.w.shape[-1]-1)
            out[:,j]=(logit(u[:,2+j*2])-self.b[j,c,k])/self.a[j,c,k]
        return out

    def joint(self,y,panel_raw,base_scale,u):
        a=self.sample(u[:,:9]);b=self.sample(u[:,9:]);n=len(a)
        posterior=self.posterior(a[:,1:]);yy=unit/(1-unit)
        components=self.cdf(yy)
        integral=weight@(((components[:,1]-components[:,0])/(1-unit))**2)
        v=integral*np.mean((posterior-self.prior)**2)
        result=dict(value=v,value_half=integral*np.mean((posterior[:n//2]-self.prior)**2),
                    bayes_mean_error=abs(posterior.mean()-self.prior))
        if y is None:return result
        def coordinates(draw):
            z=self.mu[1]+self.sd[1]*draw[:,0]
            logy=np.where(z<-35,z,np.log(np.maximum(np.logaddexp(0,z),1e-300)))
            return np.column_stack([(draw[:,1:]*self.sd[2:]+self.mu[2:]),logy])
        a,b=coordinates(a),coordinates(b)
        target=np.r_[panel_raw,np.log(y)]
        for name,scale in [('panel_energy3',PANEL_SCALE),('energy4',np.r_[base_scale[2:],base_scale[1]])]:
            dim=len(scale);left=a[:,:dim]/scale;right=b[:,:dim]/scale;obs=target[:dim]/scale
            scores=(np.linalg.norm(left-obs,axis=1)+np.linalg.norm(right-obs,axis=1)-np.linalg.norm(left-right,axis=1))/2
            result[name]=scores.mean();result[name+'_half']=scores[:n//2].mean()
        return result

def uniforms(seed):
    return qmc.Sobol(18,scramble=True,seed=seed+7651).random_base2(13)
