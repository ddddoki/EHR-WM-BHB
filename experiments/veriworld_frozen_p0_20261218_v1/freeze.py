"""Freeze the blind VeriWorld selector and matched ablations. No evaluation targets."""
import sys,time,json,itertools,os
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'veriworld_nogp_20261218_v1'
sys.path.insert(0,str(OLD))
from prep import base,blind,ref,init,load
import gates as G
from gates import B
MAIN='VeriWorld'
CORE=['no_sim','no_magnitude','no_direction','stage1','one_step','mean_only','fixed_inner']
def oldlock(folder):
    src=OLD/folder
    m=json.loads((src/'locks.json').read_bytes())
    assert ref.digest(src/'locks.json')==json.loads((src/'verified.json').read_bytes())['locks']
    assert all(ref.digest(OLD/key)==v for key,v in m['source'].items())
    return m
def constant(v):return v.reshape(1,-1).expand(4,-1)
def tilt(m,t):return m+(.5-m.new_tensor(B)[:,None])*t
def get_data(j):
    d=load(OLD/'packs_PRIVATE'/f'{j}.pt')
    x,z=d['x'],d['z']
    assert not set('A delta patient subfold group ell end lag prop bridge6 y panel mt mtf read blind'.split()).intersection(z)
    assert not set('ell end lag prop bridge6 mt mtf'.split()).intersection(x)
    a=ref.cohort(base)
    for k in range(5):
        key=f'i{j}_{k}' if j!=k else f'o{j}'
        p=load(blind/'large_PRIVATE'/f'{key}_PRIVATE.pt')
        assert p['blind_target'] and p['x']['ell'].count_nonzero()==0
        assert np.array_equal(np.flatnonzero(a['fold']==k),p['ix'])
        assert np.array_equal(np.flatnonzero(~np.isin(a['fold'],(j,k))),p['tr'])
        assert ('blind' in p)==('read' in p)==(k!=j)
        if j==k:torch.testing.assert_close(z['V'],p['x']['V'])
        else:
            idx=x['group']==(k-int(k>j))
            torch.testing.assert_close(x['V'][idx],p['x']['V'])
            torch.testing.assert_close(x['delta'][idx],p['blind']-p['read'])
    return x,z
def simple(x,z,w,kind):
    if kind=='no_sim':
        x={k:x[k] for k in G.BASE+['delta']}
        z={k:z[k] for k in G.BASE}
    return G.fit(x,z,w,kind)

@torch.no_grad()
def run():
    init()
    t0=time.time()
    before=oldlock('results')
    follow=oldlock('followup')
    dst=HERE/'frozen_PRIVATE'
    dst.mkdir(exist_ok=True)
    out=HERE/'results';out.mkdir(exist_ok=True)
    path=out/'freeze.json'
    assert not path.exists()
    m=dict(primary=MAIN,reference='moments_no_gp',budgets=B,contrasts=CORE,source=ref.digest(HERE/'freeze.py'),
           upstream=ref.digest(OLD/'followup/locks.json'),folds=[],bootstrap=4000)
    for j in range(5):
        x,z=get_data(j)
        w=x['wt'][None]/x['wt'].sum()
        prev=OLD/'follow_PRIVATE'/f'{j}.pt'
        assert ref.digest(prev)==follow['folds'][j]['seal']
        q=load(prev)
        scores={};means={}
        for k,kind in [(MAIN,'full'),('no_sim','no_sim'),('no_magnitude','no_mag'),('no_direction','no_direction'),
                       ('stage1','stage1'),('one_step','direct'),('raw_with_gate','raw')]:
            m0,t=simple(x,z,w,kind)
            scores[k]=tilt(m0,t)
            means[k]=m0[0]
            if k==MAIN:
                scores['mean_only']=constant(m0)
                scores['fixed_average']=constant(scores[k].mean(0))
                scores['fixed_inner']=constant(m0+G.inner_fixed(x)*t)
                scores['no_abs_correction']=tilt(m0,torch.maximum(m0.abs(),(z['sup']+z['sdown'])[None]))
        scores['no_sim_mean']=constant(means['no_sim'])
        scores['V_only']=constant(z['V'])
        scores['MI_only']=constant(z['MI'])
        scores['prior_iqr']=constant(z['iqr'])
        scores['random']=torch.zeros_like(scores[MAIN])
        for k,l in [(MAIN,'moments_no_gp'),('no_sim','moments_neither'),('mean_only','support_mean'),('V_only','V_only'),('MI_only','MI_only')]:
            torch.testing.assert_close(scores[k],q[l],atol=1e-10,rtol=0.)
            assert torch.equal((scores[k]*1e12).round(),(q[l]*1e12).round())
        assert torch.equal(scores[MAIN][2],scores['mean_only'][2])
        reader=blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'
        assert ref.digest(reader)==before['folds'][j]['reader']
        if j==0:m['policies']=list(scores)
        assert list(scores)==m['policies'] and all(v.isfinite().all() for v in scores.values())
        p=dst/f'{j}.pt'
        torch.save(dict(scores=scores,means=means),p)
        m['folds'].append(dict(fold=j,seal=ref.digest(p),reader=ref.digest(reader),features=ref.digest(OLD/'packs_PRIVATE'/f'{j}.pt')))
        print('Locked',j,len(scores),'policies, seconds',round(time.time()-t0,2),'MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
    ref.write_json(path,m)
    print('Frozen',ref.digest(path))
if __name__=='__main__':run()
