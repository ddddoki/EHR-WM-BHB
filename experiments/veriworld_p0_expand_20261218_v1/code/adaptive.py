"""Apply the full fixed VeriWorld support procedure to all four additional tasks."""
import sys,os,json,time,csv,hashlib
from pathlib import Path
import numpy as np, torch
os.umask(0o077)
run=Path.cwd()
prior=run.parent/'veriworld_budget_adaptive_20261217_v1'
src=run.parent/'veriworld_20261216_r2'
sys.path.insert(0,str(prior))
from train import linefit, vec, X1, X2, channels, gates, score, weights, td, ints, frac, grouped, gradients, H
import selector
torch.cuda.set_per_process_memory_fraction(.12)
start=time.monotonic()
def report(*a):print(round(time.monotonic()-start,2),*a,flush=True)
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def arrays(f):return {key:td(v) for key,v in np.load(f).items()}
def fit(k,scheme):
    if scheme=='oof':
        x=arrays(f'{k}_oof_PRIVATE.npz')
        d=x.pop('blind')-x.pop('read')
    else:
        x=arrays(f'dev{k}_x_PRIVATE.npz')
        d=arrays(src/f'dev{k}_replay_PRIVATE.npz')['delta']
    n=len(d)
    w=torch.ones_like(d)/n
    params=[linefit(vec(x,keys),d-x['V'],w,penalty).tolist() for keys,penalty in [(X1,10.),(X2,2.)]]
    h=[]
    d=d.clamp_min(0.)
    for W in weights('TRAIN',w,ints(range(n)),n,4000):
        h.append((W@d).square()/(W@d.square()).clamp_min(1e-30))
    h=torch.cat(h)
    assert h.isfinite().all() and len(h)==4001
    nz,freq=torch.unique((h[1:]*1000).round().long(),return_counts=True)
    spec=dict(name='support',type='support',grid=nz.tolist(),frequency=freq.tolist(),effective_mass=h[0].item())
    return dict(k=k,fit=scheme,params=params,policies=[spec],n_fit=n)
def freeze(folder,cfg):
    folder.mkdir(exist_ok=True)
    path=folder/'support.json'
    path.write_text(json.dumps(cfg,indent=1,allow_nan=False))
    selector.export(folder)
    return digest(folder/'selector.json')
def lock(k,scheme):
    cfg=fit(k,scheme)
    folder=Path(f'{scheme}_{k}_PRIVATE')
    md=freeze(folder,cfg)
    x=arrays(f'{k}_x_PRIVATE.npz')
    assert set(x)==set(selector.NAMES+['u'])
    Z=channels(x,[td(p) for p in cfg['params']])
    b=td(H)/100
    rule=cfg['policies'][0]
    output=score(rule,Z,Z[None],b)[0]
    portable={n:a.cpu().numpy() for n,a in x.items()}
    for h,v in zip(H,output):
        vs=selector.score(portable,h/100,folder/'selector.json')
        assert np.allclose(v.cpu().numpy(),vs,atol=1e-10,rtol=1e-9)
    values={'VeriWorld':output,'V':Z[:,0],'MI':Z[:,1],'IQR':Z[:,2],'time':-x['ell'],'static_r':Z[:,3],'static_h':Z[:,4]}
    assert all(torch.isfinite(a).all() for a in values.values())
    np.savez_compressed(folder/'rank.npz',**{key:v.cpu().numpy() for key,v in values.items()})
    info=dict(task=k,fit=scheme,n=output.shape[1],n_fit=cfg['n_fit'],rho=rule['effective_mass'],alpha=gates(rule,b).tolist(),sha256=md,rank_sha=digest(folder/'rank.npz'))
    report('LOCK',info)
    return info
def evaluate(info):
    k=info['task'];scheme=info['fit'];folder=Path(f'{scheme}_{k}_PRIVATE')
    assert info['rank_sha']==digest(folder/'rank.npz') and info['sha256']==digest(folder/'selector.json')
    scores=arrays(folder/'rank.npz')
    test=arrays(src/f'{k}_replay_PRIVATE.npz')
    d=test['delta'];n=len(d)
    assert n==info['n'] and torch.allclose(scores['V'],test['V']) and torch.allclose(scores['MI'],test['MI'])
    assert torch.allclose(test['hidden']-test['read'],d)
    b=td(H)/100
    chunks=[]
    for W in weights('TEST',torch.ones_like(d)/n,ints(range(n)),n,4000):
        parts=[]
        for name,value in scores.items():
            v=value[None].expand(4,-1) if value.ndim==1 else value
            a=torch.stack([frac(grouped(x,W),budget) for x,budget in zip(v,b)],1)
            assert ((W[:,None]*a).sum(2)-b).abs().max()<1e-9
            gain=((a-b[None,:,None])*W[:,None,:])@d
            parts.append(gain)
            if name=='VeriWorld':
                harm=(d<0).double()
                select=((W[:,None]*a)@harm)/b
                skip=((W[:,None]*(1-a))@harm)/(1-b)
                vs_full=gain-(1-b)[None,:]*(W@d)[:,None]
        chunks.append(torch.stack(parts+[select,skip,skip-select,vs_full],1).cpu().numpy())
    mat=np.concatenate(chunks)
    assert len(mat)==4001 and np.isfinite(mat).all()
    rows=[]
    def ci(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    for i,h in enumerate(H):
        for j,name in enumerate(list(scores)+['selected_negative','skipped_negative','gap','vs_full']):
            rows.append([k,scheme,n,h,name,*ci(mat[:,j,i]),*(ci(mat[:,0,i]-mat[:,j,i]) if j<len(scores) else ['']*3)])
    report('SCORED',k,scheme,n,mat[0,0].tolist(),'peak_MiB',torch.cuda.max_memory_allocated()//2**20)
    return rows
def bhb_control():
    from train import data
    x,w,p,n,a=data(False)
    cfg=json.loads((prior/'support.json').read_bytes())
    Z=channels(x,[td(p) for p in cfg['params']])
    b=td(H)/100
    vs=score(cfg['policies'][0],Z,Z[None],b)[0]
    actual=[]
    for q,v in zip(b,vs):
        p=frac(grouped(v,w[None]),q)[0]
        actual.append(float((w*(p-q))@td(a['blind']-a['read'])))
    gold=[float(r['gain']) for r in csv.DictReader((prior/'support_frozen_scores.csv').open()) if r['policy']=='support']
    assert np.allclose(actual,gold,rtol=0,atol=1e-10)
    report('BHB historical check only',actual)
    return dict(policy_hash=digest(prior/'support.json'),selector_hash=digest(prior/'selector.json'),historical_only=actual)
if __name__=='__main__':
    gradients()
    bhb=bhb_control()
    meta=[lock(k,scheme) for scheme in ['oof','cal'] for k in [7,8,9,4,27,28,29,24]]
    path=Path('locked.json')
    path.write_text(json.dumps(dict(bhb=bhb,tasks=meta),indent=2))
    report('all_locked',digest(path))
    with open('results.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('task fit patients budget metric estimate lower upper adaptive_minus_metric difference_low difference_high'.split())
        for entry in meta:
            writer.writerows(evaluate(entry));f.flush()
    report('complete')
