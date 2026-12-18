"""Forward-time GP sensitivity, no access to target time during training or inference."""
import os,sys,itertools,time,math
from pathlib import Path
import torch,numpy as np
HERE=Path(__file__).resolve().parent
old=HERE.parent/'veriworld_p0_20261218_v2'/'blind'
sys.path.insert(0,str(old))
from nested import cohort,save,blind_query
import mtexpert as mt

def horizons(release):
    # Uniform quadrature over the remaining 12 h forecast window.
    assert (release>0).all() and (release<=12+1.e-5).all()
    return release[:,None]+(12-release[:,None]).clamp_min(0.)*release.new_tensor([.125,.375,.625,.875])
def train(data,rel,seed):
    (t,j,z,v,q,ps),y,w,lengths,hidden,mu,sd=data
    assert not q.count_nonzero() and not hidden[4].count_nonzero()
    net=mt._MTGP().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    rng=np.random.default_rng(seed)
    H=horizons(rel.repeat_interleave(2).to(t))
    for epoch in range(8):
        order=rng.permutation(len(y))
        for off in range(0,len(y),mt.BATCH):
            ids=order[off:off+mt.BATCH]
            n=max(1,int(lengths[ids].max()))
            b=torch.as_tensor(ids,device=t.device)
            m,s=net(*(a[b,:n].repeat_interleave(4,0) for a in (t,j,z,v)),H[b].flatten())
            ll=-.5*((y[b,None]-m.view(-1,4))/s.view(-1,4)).square()-s.view(-1,4).log()
            loss=((math.log(4)-ll.logsumexp(1))*w[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            if not off and not epoch:assert norm>0 and all(p.grad is not None for p in net.parameters())
            opt.step()
    return net.eval()
@torch.no_grad()
def integrate(net,hidden,mu,sd,releases):
    H=horizons(releases)
    scores=torch.stack([net.value((*hidden[:4],t,hidden[5]),mu,sd) for t in H.unbind(1)],1)
    assert torch.isfinite(scores).all() and scores.min()>=-1.e-12
    return scores
def run():
    os.umask(0o077)
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.05)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    a=cohort()
    assert not np.any(a['q'][:,0])
    start=time.monotonic()
    dest=HERE/'gp_PRIVATE'
    dest.mkdir(exist_ok=True)
    for i,held in enumerate([(i,) for i in range(5)]+list(itertools.combinations(range(5),2))):
        mask=np.isin(a['fold'],held)
        tr,ix=np.flatnonzero(~mask),np.flatnonzero(mask)
        data=mt._data(a,tr,ix,'cuda')
        rel=torch.as_tensor(a['q'][:,2]*12,device='cuda',dtype=torch.float64)
        scores=[]
        for seed in mt.SEEDS:
            net=train(data,rel[tr],seed)
            scores.append(integrate(net,*data[4:],rel[ix]))
        values=torch.stack(scores).mean(0)
        for j in held:
            name=f'o{j}' if len(held)==1 else f'i{next(k for k in held if k!=j)}_{j}'
            rows=a['fold'][ix]==j
            s=values[rows]
            save(dest/(name+'.pt'),dict(ix=ix[rows],tr=tr,blind_target=True,extra=dict(mtf=s.mean(1),mtspan=s.std(1))))
        print('group',i+1,'of 15','total_s',round(time.monotonic()-start,1),'peak_MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('finished')
if __name__=='__main__':run()
