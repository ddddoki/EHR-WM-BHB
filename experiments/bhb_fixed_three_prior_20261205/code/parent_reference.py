"""Equal-weight reference using the original archived joint model for all three seeds."""
import os,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[4];os.chdir(ROOT)
sys.path.insert(0,str(HERE.parent/"bhb_unified_heads_20261205"))
from score_sources import ev,pe,b
def dist(z,stem,mask):
    w,m,s=[z[stem+"_"+k][mask].astype(float) for k in "wms"]
    return w/w.sum(1,keepdims=True),m,s
def combine(laws,weights):
    return tuple(np.concatenate([q[j]*weights[:,i:i+1] if j==0 else q[j] for i,q in enumerate(laws)],axis=1) for j in range(3))
def main():
    tmp=ROOT/"tmp"/HERE.name
    for sp in ("dev","outer"):
        _,_,am,ya,_=pe.case_data(sp,"A");_,dt,bm,y,_=pe.case_data(sp,"B");r=dt["panel"][bm].astype(float)
        zs=[ev.load("parent",s,sp) for s in b.SEEDS];aweights=np.full((len(ya),3),1/3);bweights=np.full((len(y),3),1/3)
        lawA=combine([dist(z,"A",am) for z in zs],aweights)
        joint=[];ll=[]
        for z in zs:
            pi,x,L,ym,beta,sd=[z[k][bm].astype(float) for k in ("pi","xm","L","m","beta","sd")]
            pi,xm,cov=b.old.joint_arrays(pi,x,L[:,None],ym,beta[:,None],sd[:,None]);joint.append((pi,xm,cov))
            residual=r[:,None,:]-x
            white=np.linalg.solve(L,residual.transpose(0,2,1)).transpose(0,2,1)
            ll.append(logsumexp(np.log(pi)-.5*(white**2).sum(-1),axis=1)-np.log(L.diagonal(axis1=1,axis2=2)).sum(1))
        log=np.stack(ll,1);mass=np.exp(log-logsumexp(log,1,keepdims=True))
        blind=b.sc.score_dist(combine([dist(z,"blind",bm) for z in zs],bweights),y)
        read=b.sc.score_dist(combine([dist(z,"read",bm) for z in zs],mass),y)
        w=np.concatenate([j[0]/3 for j in joint],1);mu=np.concatenate([j[1] for j in joint],1);cov=np.concatenate([j[2] for j in joint],1)
        es=b.old.score_joint((w,mu,cov),y,r,b.SD)["energy4"]
        np.savez_compressed(tmp/f"{sp}-parent_PRIVATE.npz",B1=b.sc.score_dist(lawA,ya)["crps"],B2=blind["crps"]-read["crps"],
                B4=read["brier"],B5=es,read_crps=read["crps"],blind_B=blind["crps"])
if __name__=="__main__":main()
