"""Recompute blind scenario summaries from frozen reader packs. No GP inputs."""
import sys,os,time,json,hashlib
from pathlib import Path
import numpy as np,torch
here=Path(__file__).resolve().parent
base=here.parent
v2=base/'veriworld_p0_20261218_v2'
old=base/'veriworld_p02_blind_20261218_v1'
blind=v2/'blind'
sys.path[:0]=[str(v2/'ablate'),str(blind)]
import run_ablation as ref
import direction
from selector_ablation import merge
def init():
    os.umask(0o077)
    assert __debug__ and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.064)
def load(p):return torch.load(p,weights_only=False,map_location='cuda')
OUTCOMES=set('y panel delta read blind A mt mtf'.split())
HORIZON_INPUTS=set('ell lag prop freshness bridge6 end'.split())
def extract(pack, extra, ev, query, wt):
    """Only panel times enter the blind feature extractor. No targets or panels."""
    x = {k: pack["x"][k] for k in "V MI iqr med u risk entropy density".split()}
    if query.shape != (len(wt), 2):
        raise ValueError("Blind feature extraction accepts exactly two panel times")
    times = (query * 43200.).round().T / 3600.
    pt, ta = times[-2:]

    def last(ch, fill):
        ok = ev[:, :, 0] == ch
        time = torch.where(ok, ev[:, :, 2] * 72, -100.)
        tt, idx = time.max(1)
        val = ev[:, :, 1].gather(1, idx[:, None])[:, 0]
        return (torch.where(tt >= -72.1, val, fill),
                torch.where(tt >= -72.1, -tt, 72.), ok.sum(1).double())

    glu, _, _ = last(1, 2.3)
    na, _, _ = last(3, 136.)
    cl, _, _ = last(4, 102.)
    bc, age, count = last(5, 17.)
    x.update(wt=wt, pt=pt, ta=ta, delay=ta-pt, glu=glu, bc=bc, gap=na-cl-bc,
             age=torch.log1p(age), available=(count > 0).double(),
             rare=(x["density"] == 1).double(), lnn=torch.log1p(x["density"]),
             stale=pt+age.clamp_max(12.))
    means, explained, scales = [], [], []
    for g in pack["gs"]:
        w, m, sd = g["w"], g["m"], g["t"]
        means.append((w*m).sum(1))
        explained.append((w*(1-(g["s"]/sd).square())).sum(1))
        scales.append((w*sd).sum(1))
    x.update(disp=torch.stack(means).std(0), explain=torch.stack(explained).mean(0),
             spread=torch.stack(scales).mean(0),
             conf=x["V"]/(x["V"]+extra["dis"]+1.e-12))
    assert not (OUTCOMES & x.keys())
    assert not (HORIZON_INPUTS & x.keys())
    assert all(v.shape == wt.shape and v.isfinite().all() for v in x.values())
    return x



@torch.no_grad()
def main():
    init()
    start=time.time()
    path=here/'packs_PRIVATE'
    path.mkdir(exist_ok=True)
    a=ref.cohort(base)
    with np.load(base/ref.INPUT,allow_pickle=False) as raw:q=raw['q'][:,1:].copy()
    assert q.shape==(194,2)
    for j in range(5):
        train=[]
        for k in range(5):
            inner=j!=k
            stem=f'i{j}_{k}' if inner else f'o{j}'
            t=load(blind/'large_PRIVATE'/(stem+'_PRIVATE.pt'))
            s=load(old/'sim_PRIVATE'/(stem+'.pt'))
            ix=np.flatnonzero(a['fold']==k)
            tr=np.flatnonzero(~np.isin(a['fold'],(j,k)))
            for pack in (t,s):
                assert pack['blind_target'] and np.array_equal(pack['ix'],ix) and np.array_equal(pack['tr'],tr)
            for key in ['pid','draw']:
                assert set(a[key][tr]).isdisjoint(a[key][np.isin(a['fold'],(j,k))])
            assert ('blind' in t)==('read' in t)==inner and not t['x']['ell'].count_nonzero()
            assert torch.equal(t['x']['ta'],ref.td(q[ix,-1])*12.)
            assert torch.equal(t['x']['density'],ref.td(a['density'][ix]))
            extra=direction.augment(t,None,inner)
            u=extract(t,extra,ref.td(a['ev'][ix]),ref.td(q[ix]),ref.td(a['w'][ix]))
            assert set(s['extra'])==set('sv sup sdown ssd spos sq10 sq50 sq90 shi slo sasd srise sfall sright sleft sdis sms smin smax'.split())
            u.update(extra)
            u.update(s['extra'])
            torch.testing.assert_close(u['V'],u['sv'],atol=2e-9,rtol=1e-7)
            torch.testing.assert_close(u['dis'],u['sdis'],atol=2e-9,rtol=1e-7)
            assert not HORIZON_INPUTS.intersection(u)
            assert all(v.isfinite().all() and v.shape==(len(ix),) for v in u.values())
            if inner:
                u['delta']=t['blind']-t['read']
                ids,p=np.unique(a['pid'][ix],return_inverse=True)
                sub=np.random.default_rng(81731+k).permutation(len(ids))%4
                u['patient']=torch.as_tensor(p,device='cuda')
                u['subfold']=torch.as_tensor(sub[p],device='cuda')
                u['group']=torch.full_like(u['patient'],len(train))
                train.append(u)
            else:
                assert not OUTCOMES.intersection(u)
                z=u
        x=merge(train)
        assert abs(float(x['wt'].sum()+z['wt'].sum())-132)<1e-8
        torch.save(dict(x=x,z=z),path/f'{j}.pt')
        print('prepared',j,'seconds',round(time.time()-start,2),'peak_MiB',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':main()
