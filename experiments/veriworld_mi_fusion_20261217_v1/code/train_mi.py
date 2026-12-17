"""Reconstruct conditional MI on training OOF predictions only, with archived R1 functions."""
import os, math, time
from pathlib import Path
import numpy as np, torch
from laws import cdf, invcdf, td, gauss, coordinates, physical
os.umask(0o077)
R=Path('../veriworld_20261216_r1')
def take(x,i):
    if isinstance(x,dict): return {k:take(v,i) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [take(v,i) for v in x]
    return x[i]
# Load only the tensor functions of the trusted, frozen experiment versions.
for file,lo,hi in [(Path("ensemble.py"),"def tidy","def lookup"),(R/"replay.py","def mixlog","def revision")]:
    src=file.read_text()
    exec(src[src.index(lo):src.index(hi)])
def main():
    st=time.monotonic()
    ms=[torch.load(R/f"{k}-train_PRIVATE.pt",map_location="cuda",weights_only=True) for k in (1204,4921,7351)]
    tr=np.load(R/'train_align_PRIVATE.npz')
    assert len(tr['V'])==147 and len(np.unique(tr['pid']))==102
    for m in ms:
        assert np.array_equal(m['fold'].cpu().numpy(),tr['fold'])
        assert np.allclose(m['weight'].cpu().numpy(),tr['w'])
        assert torch.equal(ms[0]['person'],m['person'])
    assert all(len(set(tr['fold'][tr['pid']==p]))==1 for p in set(tr['pid']))
    law=pool([tidy(m['alaw']) for m in ms])
    gs=[geometry(m,slice(0,2)) for m in ms]
    assert all(x.is_cuda for x in law)
    panel=draw_panel(gs[0],uniform(2,5,5839))[0].detach().requires_grad_()
    x=cdf(take(law,slice(0,2)),td([[0.,1.],[0.,1.]])).clamp(1e-13,1-1e-13)
    post=conditional(gs,panel,[invcdf(marginal(g),x) for g in gs])[0]
    post.square().sum().backward()
    assert panel.grad.isfinite().all() and panel.grad.abs().sum()>0
    print("CUDA gradient probe passed",torch.cuda.get_device_name(),torch.__version__,flush=True)
    out=[];vv=[]
    with torch.no_grad():
        for i in range(0,147,12):
            ix=slice(i,i+12)
            gs=[geometry(m,ix) for m in ms]
            vv.append(value(take(law,ix),gs))
            vals=[]
            for seed in (2909,3923,5101,6173):
                u=uniform(1024,5,seed)
                for g in gs:
                    p,y=draw_panel(g,u)
                    vals.append(mi(gs,p,cdf(marginal(g),y)))
            out.append(torch.stack(vals).mean(0))
            print(min(i+12,147),"windows processed",round(time.monotonic()-st,1),flush=True)
    err=np.max(np.abs(torch.cat(vv).cpu().numpy()-tr['V']))
    assert err<1e-8 and torch.cat(out).isfinite().all()
    np.save('oof_MI_PRIVATE.npy',torch.cat(out).cpu().numpy())
    print('Verified V max_abs',err,'GPU peak MiB',torch.cuda.max_memory_allocated()/2**20)
if __name__=='__main__':main()
