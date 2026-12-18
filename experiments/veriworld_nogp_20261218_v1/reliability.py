"""Third exploration, gating the *increment* over an analytic history anchor.
No labels/recorded panels on the held-out side. Units are CRPS throughout.
"""
import torch
import gates as G
B=G.B
VARIANTS=['margin','precision','signal','agreement']
CONTROLS=['no_sim','no_mag','no_direction','stage1','direct','fixed','mean','ungated']
KINDS=['full','no_mag','no_direction','stage1','direct']
def admission(s,w,b):
    # Use training covariates for each bootstrap cutoff, not test-pool outcomes.
    n=w.shape[1]
    train=s[:,:,:n]
    mu=(w[:,None]*train).sum(-1,keepdim=True)
    sd=(w[:,None]*(train-mu).square()).sum(-1,keepdim=True).sqrt().clamp_min(1.e-8)
    u=(train-mu)/sd
    v=(s[:,:,n:]-mu)/sd
    lo,hi=u.amin(2,keepdim=True)-12,u.amax(2,keepdim=True)+12
    for _ in range(44):
        c=(lo+hi)*.5
        mass=(w[:,None]*torch.sigmoid(5*(u-c))).sum(2,keepdim=True)
        lo,hi=torch.where(mass>b,c,lo),torch.where(mass>b,hi,c)
    assert (mass-b).abs().max()<1e-8
    p=torch.sigmoid(5*(v-c)).mean(0)
    return 4*p*(1-p)

@torch.no_grad()
def predict(x,z,j):
    assert not set('A delta patient subfold group ell end lag y panel mt mtf'.split()).intersection(z)
    w=G.training_weights(x,j)
    u=x['wt'][None]/x['wt'].sum()
    b=w.new_tensor(B)[None,:,None]
    batch={k:torch.cat([x[k],z[k]]) for k in z}
    n=len(x['wt'])
    def model(kind):
        a,h=x,batch
        if kind=='no_sim':
            a={k:x[k] for k in G.BASE+['delta']}
            h={k:batch[k] for k in G.BASE}
        def score(weights):
            m,t=G.fit(a,h,weights,kind)
            return m[:,None]+(.5-b)*t[:,None]
        return score(u)[0,:,n:],score(w)
    H,Hstar=model('no_sim')
    Hstar=Hstar[:,:,n:]
    VH=Hstar.var(0)
    out={}
    for kind in KINDS:
        V,Vstar=model(kind)
        ambiguity=admission(Vstar,w,b)
        Vstar=Vstar[:,:,n:]
        VS=Vstar.var(0)
        precision=(VH+1e-12)/(VH+VS+2e-12)
        gap=(V-H).square()
        # These are heuristics. Precision ignores the common covariance;
        # signal uses the paired contrast. Neither estimates the true MSE.
        alpha={'margin':1.-ambiguity*(1.-precision),
               'precision':precision,
               'signal':gap/(gap+(Vstar-Hstar).var(0)+1e-12),
               'agreement':z['conf'][None].expand_as(H)}
        for name,a in alpha.items():
            assert a.amin()>=-1e-12 and a.amax()<=1.+1e-12
            v=H+a*(V-H)
            if kind=='full':
                out[name]=v
                out[name+'_no_sim']=H
                out[name+'_ungated']=V
                out[name+'_fixed']=G.frozen(v)
                out[name+'_mean']=v[2:3].expand_as(v)
                out[name+'_fixed_reliability']=H+a.mean(0,keepdim=True)*(V-H)
                out[name+'_neither']=G.frozen(H)
                out[name+'_half']=.5*(V+H)
            else:out[name+'_'+kind]=v
    return out
