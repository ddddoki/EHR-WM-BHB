"""Paired capability diagnostics for frozen unknown-time BHB replay."""
from pathlib import Path
import sys,os,time,json,csv
import numpy as np
import torch
os.umask(0o077)
HERE=Path(__file__).resolve().parent
BENCH=HERE.parent/'veriworld_selector_bench_20261219_v1'
sys.path.insert(0,str(BENCH))
import run as B
from metrics import init,ref,load,E,frozen,get_data,MAIN,blind,OUT,outcomes,constant
EXTERNAL={'EHR-WM_raw':'EHR','Health-WM_raw':'Health','CircuITS_raw':'CircuITS'}
PROXY=('random','MI_only','prior_iqr')
def proxy(x,z,key):
    # A separate training-only scale diagnostic for non-cardinal rules.
    # Never changes the score vector supplied to the allocation code.
    y=x['delta'].double()
    w=x['wt'].double()/x['wt'].double().sum()
    base=w@y
    if key=='random':return torch.ones_like(z['V'])*base
    k={'MI_only':'MI','prior_iqr':'iqr'}[key]
    a=x[k].double()
    center=w@a
    var=w@(a-center).square()
    slope=((w@((a-center)*(y-base)))/var.clamp_min(1.e-14)).clamp_min(0)
    return base+slope*(z[k].double()-center)

def readrows(p):
    with p.open() as fp: return list(csv.DictReader(fp))

def seal():
    assert ref.digest(OUT/'freeze.json')==B.LOCK
    assert ref.digest(OUT/'world'/'locks.json')==B.WORLD
    m=json.loads((OUT/'world'/'locks.json').read_bytes())
    assert ref.digest(BENCH/'run.py')=='014cb49f95c6e74c171acf18b814d8bb66f238f888830b5e1dbd2c4accab1e3b'
    assert ref.digest(BENCH/'results/gains.csv')=='d59ff6f380481bab3a6779bdfd14e98232243b9f4497411a437f5fca9050bfb9'
    states=frozen()
    sealed=[]
    for j,st in enumerate(states):
        x,z=get_data(j)
        matched=B.SRC/'matched_PRIVATE'/f'{j}.pt'
        assert ref.digest(matched)==m['folds'][j]
        w=load(matched)
        scores={k:st['scores'][k] for k in (MAIN,'no_sim','random','V_only','MI_only','prior_iqr')}
        for key in scores: torch.testing.assert_close(scores[key],w[key])
        scores.update({key:w[key] for key in EXTERNAL})
        scores.update(B.learners(x,z))
        assert len(scores)==12 and all(t.shape==(4,len(z['V'])) for t in scores.values())
        est={k:t[2].clone() for k,t in scores.items()}
        for k in [MAIN,'no_sim']: torch.testing.assert_close(est[k],st['means'][k])
        for k in PROXY: est[k]=proxy(x,z,k)
        assert all(v.is_cuda and v.isfinite().all() for v in est.values())
        sealed.append((scores,est))
    print('All 12 score vectors and diagnostics locked',flush=True)
    return sealed

@torch.no_grad()
def run():
    t0=time.time()
    out=HERE/'results'
    assert not (out/'summary.json').exists()
    trials=seal()
    a,y=outcomes()
    cache={k:load(HERE/'native_PRIVATE'/(name+'.pt')) for k,name in EXTERNAL.items()}
    assert all(len(q)==5 for q in cache.values())
    folds=[];totals={}; discrepancies={k:0. for k in EXTERNAL}
    for j,(scores,est) in enumerate(trials):
        n,W=ref.samples(a,j)
        assert W.shape[0]==4001
        h,r=E.full_replay(load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'),y)
        vals,c,err=E.calc(scores,W,h,r)
        assert err<1e-9
        folds.append((n,vals,c))
        def store(key,t):
            assert t.device==W.device and t.isfinite().all() and t.shape==h.shape
            totals[key]=totals.get(key,0.)+n/132*(W@t.double()).cpu().numpy()
        def diag(scope,k,v,d):
            store((scope,k,'mse'),(v-d).square())
            store((scope,k,'bias'),v-d)
            store((scope,k,'avg_value'),v)
            store((scope,k,'mae'),(v-d).abs())
        def reader(k,h0,r0):
            store(('reader',k,'hidden'),h0)
            store(('reader',k,'read'),r0)
            store(('reader',k,'gain'),h0-r0)
        reader(MAIN,h,r)
        diag('own',MAIN,est[MAIN],h-r)
        diag('own','V_only',est['V_only'],h-r)
        for k,src in cache.items():
            q=src[j]
            assert np.array_equal(q['ix'],np.flatnonzero(a['fold']==j))
            torch.testing.assert_close(q['v'],est[k],rtol=1e-4,atol=1e-6)
            discrepancies[k]=max(discrepancies[k],float((q['v']-est[k]).abs().max()))
            reader(k,q['h'],q['r'])
            diag('own',k,q['v'],q['h']-q['r'])
        for k,v in est.items():diag('shared',k,v,h-r)
        print('paired fold',j,'elapsed',round(time.time()-t0,2),flush=True)
    alloc,_=E.aggregate(folds)
    checks=[]
    for row in readrows(BENCH/'results/gains.csv'):
        pred=alloc['patient',row['policy']][:,E.BUDGETS.index(row['budget'])]
        checks.extend(abs(x-float(row[y])) for x,y in zip(E.ci(pred[:,0])+E.ci(pred[:,1]),'gain gain_low gain_high crps crps_low crps_high'.split()))
    for row in readrows(OUT/'ablation/calibration.csv'):
        k=row['model']
        if k not in (MAIN,'V_only','no_sim'):continue
        for metric,cols in [('mse',['mse','low','high']),('bias',['bias','bias_low','bias_high'])]:
            checks.extend(abs(x-float(row[y])) for x,y in zip(E.ci(totals['shared',k,metric]),cols))
    assert len(checks)==378 and max(checks)<1.e-9,(len(checks),max(checks))
    assert abs(totals['reader',MAIN,'gain'][0]-.11852495252571131)<1.e-9
    for k in [MAIN,*EXTERNAL]:
        h,r,g=[totals['reader',k,m] for m in ('hidden','read','gain')]
        assert np.max(abs(h-r-g))<1e-10
        totals['reader',k,'pct']=100*g/h
    for k in trials[0][0]:
        totals['shared',k,'mse_minus_full']=totals['shared',k,'mse']-totals['shared',MAIN,'mse']
    for k in EXTERNAL:
        for m in ['hidden','read','gain']:
            totals['reader',k,m+'_minus_full']=totals['reader',k,m]-totals['reader',MAIN,m]
    lines=[]
    for (scope,k,metric),arr in totals.items():
        assert arr.shape==(4001,) and np.isfinite(arr).all()
        lines.append([scope,k,metric,*E.ci(arr)])
    out.mkdir(exist_ok=True)
    file=out/'capabilities.csv'
    ref.write_csv(file,'scope policy metric estimate low high',lines)
    result=dict(patients=132,draws=135,windows=194,outer_folds=5,replicates=4000,
        refit_seeds=[1204,4921,7351],models=list(EXTERNAL.values()),n_fits=45,
        checked=len(checks),max_abs_error=max(checks),max_value_error=discrepancies,
        primary_lock=B.LOCK,world_lock=B.WORLD,
        scoring_seconds=round(time.time()-t0,2),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
        hashes={p.name:ref.digest(p) for p in [file,HERE/'native.py',Path(__file__)]})
    ref.write_json(out/'summary.json',result)
    print('SUCCESS',json.dumps(result),flush=True)
if __name__=='__main__':
    init()
    B.check()
    run()
