import sys,os
from pathlib import Path
P=Path.cwd()
R=P.parent/'veriworld_20261216_r2'
sys.path.insert(0,str(R))
os.chdir(R)
from evaluate import *
torch.cuda.set_per_process_memory_fraction(.11)
@torch.inference_mode()
def extract(net,x,ix,ym,ys,cut):
    f=pack(net,x,ix)
    w,m,s=marginal(f)
    logp=w.reshape(len(ix),3,4).log_softmax(-1)
    ent=-(logp.exp()*logp).sum(-1).mean(-1)
    def cdf(z):return (w.exp()[:,None,:]*Phi((z[...,None]-m[:,None,:])/s[:,None,:])).sum(-1)
    q=w.new_tensor([.25,.5,.75])
    lo=(m-10*s).amin(1,keepdim=True);hi=(m+10*s).amax(1,keepdim=True)
    for j in range(40):
        mid=(lo+hi)*.5; l=cdf(mid)<q
        lo,hi=torch.where(l,mid,lo),torch.where(l,hi,mid)
    quant=(mid*ys+ym).exp()
    u=cdf(cut.reshape(1,1))[:,0]
    h,_,ta=(x[0][ix].double()*12).T
    # Reconstruct collection minute from release lag and turnaround, ignoring padding.
    ages=(x[2][ix,:,1]+x[2][ix,:,2]).mul(4320).round().masked_fill(x[1][ix]==0,-1).sort(1).values
    density=((ages[:,1:]!=ages[:,:-1])&(ages[:,1:]>=0)).sum(1)+(ages[:,0]>=0).long()
    return dict(iqr=quant[:,2]-quant[:,0],med=quant[:,1],entropy=ent,u=u,risk=1-u,ta=ta,ell=h-ta,density=density.double())
@torch.inference_mode()
def prepare(k):
    x,(tr,dv,te),r,y,ym,ys=split_data(k)
    cut=torch.quantile(y[tr].double(),.75)
    net=[]
    for seed in (1204,4921,7351):
        model=World().cuda().eval()
        model.load_state_dict(torch.load(f'{k}_{seed}_PRIVATE.pt',map_location='cuda',weights_only=True)['model'])
        net.append(model)
    for prefix,idx in [('dev',dv),('',te)]:
        batch=[extract(net,x,ix,ym,ys,cut) for ix in idx.split(384)]
        z={key:torch.cat([b[key] for b in batch]) for key in batch[0]}
        old=torch.load(f'{prefix}{k}_pre_PRIVATE.pt',map_location='cuda',weights_only=True)
        assert torch.allclose(z['ell'],-12*old['short'].double(),atol=2e-5)
        z.update(V=old['V'],MI=old['MI'])
        assert all(t.isfinite().all() and len(t)==len(idx) for t in z.values())
        np.savez_compressed(P/f'{prefix}{k}_x_PRIVATE.npz',**{a:b.cpu().numpy() for a,b in z.items()})
        log('features',task=k,split=prefix or 'test',n=len(idx),peak=torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
    for k in sys.argv[1:]:prepare(int(k))
    log('complete')
