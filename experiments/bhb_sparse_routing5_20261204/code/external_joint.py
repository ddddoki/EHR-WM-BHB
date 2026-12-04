"""Rebuild the frozen MTGP and NCDSSM blind joint law at the two true sampling times."""
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve,block_diag
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_five_supp_20261204'))
import panel as frozen
def gp_joint(ck):
    state={k:v.double().numpy() for k,v in ck['state'].items()}
    B=state['factor']@state['factor'].T;noise=np.exp(state['raw_noise'])+.002
    length=np.exp(np.clip(state['log_length'].item(),-1,5));mu=np.array(ck['mu']);sd=np.array(ck['sd']);j=np.array([2,3,4,1])
    def query(r):
        times=np.array([r['ps']]*3+[r['t']]);ent=[(t,i,x) for t,vs in r['seq'] for i,x in enumerate(vs) if x is not None]
        C=B[np.ix_(j,j)]*np.exp(-abs(times[:,None]-times[None])/length)+np.diag(noise[j]);m=state['bias'][j].copy()
        if ent:
            t,i,x=map(np.array,zip(*ent));i=i.astype(int)
            L=cho_factor(B[np.ix_(i,i)]*np.exp(-abs(t[:,None]-t[None])/length)+np.diag(noise[i]),lower=True)
            cross=B[np.ix_(i,j)]*np.exp(-abs(t[:,None]-times[None])/length)
            sol=cho_solve(L,cross);m+=sol.T@((x-mu[i])/sd[i]-state['bias'][i]);C-=cross.T@sol
        return mu[j]+sd[j]*m,C*sd[j,None]*sd[None,j]
    return query
def ncd_joint(ck):
    from ncdssm.inference import nonlinear_step
    model=frozen.make('NCDSSM-NL').eval().cuda();model.load_state_dict(ck['state'])
    core=model.ext.core;base=core.base_ssm;loc=np.array(ck['mu']);scale=np.array(ck['sd']);j=np.array([2,3,4,1])
    def query(r):
        t,x,mask=[a.cuda() for a in frozen.raw_batch([r],loc,scale)]
        use=mask[0].any(-1);ti=t[0,use];start=ti[0].item();ti=(ti-start)/12
        mm=mask[:,use];aux=core.aux_inference_net(x[:,use],mm,deterministic=True)[0][0]
        post=base.filter(aux,mm,ti)['last_filtered_dist'];ts=(r['ps']-start)/12;tt=(r['t']-start)/12
        mu,L,_=base.predict_step(*post,base.dynamics,float(ti[-1]),ts,.25,'euler')
        H=base.H;P=L[0]@L[0].T;X=(H@P@H.T+base.R+torch.diag(core.y_emission_net(mu).variance[0]))[2:,2:]
        m1=(H@mu[0])[2:]
        m2,S,_=base.predict_step(mu,L,base.dynamics,ts,tt,.25,'euler')
        phi=torch.eye(mu.shape[1],device='cuda')[None];noise=torch.zeros_like(phi)
        while ts<tt:
            step=min(.25,tt-ts)
            if step<1e-5:break
            mu,phi,noise=nonlinear_step(mu,phi,noise,ts,step,base.dynamics,'euler');ts+=step
        cov=(H@(S[0]@S[0].T)@H.T+base.R+torch.diag(core.y_emission_net(m2).variance[0]))[1,1]
        cross=H[2:]@P@phi[0].T@H[1]
        C=torch.cat((torch.cat((X,cross[:,None]),1),torch.cat((cross,cov[None]))[None]),0)
        z=torch.cat((m1,(H@m2[0])[1:2])).detach().double().cpu().numpy()
        return loc[j]+scale[j]*z,C.detach().double().cpu().numpy()*scale[j,None]*scale[None,j]
    return query
def build(rows):
    out={}
    for m,func in [('MTGP',gp_joint),('NCDSSM-NL',ncd_joint)]:
        q=func(torch.load(frozen.BASE/(m+'-B.pt'),map_location='cpu',weights_only=True))
        out[m]=[q(r) for r in rows]
        assert min(np.linalg.eigvalsh(c).min() for _,c in out[m])>0
    return out

