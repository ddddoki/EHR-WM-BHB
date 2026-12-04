"""Patient-level validation and paired comparisons using the original, unmodified scoring functions."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import pickle
import sys
import numpy as np
import torch
from scipy.special import ndtr
from risk_pool import BrierPool,BetaReadout,exceedance
from infer_read import PostReportForecaster
import score_five as old
sc=old.sc
HERE=Path(__file__).resolve().parent
TMP=Path('tmp')/HERE.name
OUT=Path('现在的研究工作/实验结果')/HERE.name
PRIOR=Path('tmp/bhb_sparse_readout_rerun_20261204')
NAMES=('selective','NCDSSM-NL','equal_pool','brier_pool','beta')

def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def evaluate():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    keys,d=sc.cat('inner_validation','B')
    label=d['y']
    event=(label>=3).astype(float)
    for k,x in zip(keys,d['x']):
        k['n_reports']=len(np.unique(x[x[:,1]>0,0]))
    allkeys,_=sc.cat('train','B')
    trkeys=sc.selected(allkeys,'natural')
    assert {r['pid'] for r in allkeys}.isdisjoint({r['pid'] for r in keys})
    state=torch.load(TMP/'risk-head.pt',weights_only=True,map_location='cpu')
    pool=BrierPool();pool.load_state_dict(state['pool'])
    beta=BetaReadout();beta.load_state_dict(state['beta'])
    # This inference preprocessor is used exactly as in the running entry point.
    adapter=PostReportForecaster('tmp/bhb_five/NCDSSM-NL-B.pt',float(pool.ncd_weight))
    with gzip.open('tmp/bhb_five/cases_PRIVATE.pgz','rb') as f:
        index={old.casekey(r):r for r in pickle.load(f)[1] if r['arm']=='read' and r['task']=='B'}
    rows=[index[old.casekey(r)] for r in keys]
    ref=adapter.reference_moments(rows)
    ncd=(np.ones((len(label),1)),ref[:,0:1],ref[:,1:2])
    ns=sc.score_dist(ncd,label)
    archive=old.externals('B',keys)['NCDSSM-NL']
    replay={k:float(abs(ns[k]-archive[k]).max()) for k in ('prob','brier','crps')}
    assert max(replay.values())<2e-4,replay
    per_seed=[];runs={m:[] for m in NAMES};max_tail=0.;identity=0.
    for seed in old.SEEDS:
        raw=old.npz(PRIOR/f'{seed}-B-reference_PRIVATE.npz')
        dt=tuple(torch.tensor(raw['read_'+k],dtype=torch.float64) for k in 'wms')
        sm=sc.score_dist(tuple(v.numpy() for v in dt),label)
        reference=torch.as_tensor(ref)
        for m in NAMES:
            if m=='beta':
                p=beta(exceedance(dt)).detach().numpy()
                scores=dict(prob=p,brier=(p-event)**2,event=event)
            elif m=='selective':scores=sm
            elif m=='NCDSSM-NL':scores=ns
            else:
                model=pool if m=='brier_pool' else BrierPool(.5)
                law=model.read_distribution(dt,reference[:,0],reference[:,1])
                scores=sc.score_dist(tuple(v.numpy() for v in law),label)
                expected=model(exceedance(dt),torch.as_tensor(ns['prob'])).numpy()
                max_tail=max(max_tail,float(np.max(abs(expected-scores['prob']))))
                if seed==old.SEEDS[0] and m=='brier_pool':
                    live,tail=adapter(tuple(v[:3] for v in dt),rows[:3])
                    identity=max(float((v[:3]-w).abs().max()) for v,w in zip(law,live))
                    assert identity<1e-5
            records=sc.attach(keys,scores)
            runs[m].append(records)
            per_seed.append(sc.aggregate(sc.selected(records,'natural'),['brier']+(['crps'] if 'crps' in scores else []),dict(model=m,seed=seed)))
    assert max_tail<1e-12,max_tail
    metrics=['prob','event','brier','crps','mae','wis','coverage90','width90']
    sets={m:sc.trial_mean(reps,[k for k in metrics if m!='beta' or k in ('prob','event','brier')]) for m,reps in runs.items()}
    summary=[];strata=[];sparsity=[];pairs=[];influence=[]
    for m,records in sets.items():
        for mode in ('natural','mask','keep'):
            sel=sc.selected(records,mode)
            fields=[k for k in metrics if k in sel[0]]
            summary.append(sc.aggregate(sel,fields,dict(model=m,history=mode)))
        rr=sc.selected(records,'natural')
        weights=sc.patient_weights(rr)
        for is_high in (False,True):
            mask=(np.array([r['y'] for r in rr])>=3)==is_high
            strata.append(dict(model=m,high=is_high,targets=len({r['target'] for r,i in zip(rr,mask) if i}),
                               **{k:np.average([r[k] for r,i in zip(rr,mask) if i],weights=weights[mask]) for k in ('prob','brier')}))
        for level in ('at_most_one','at_least_two'):
            sl=[r for r in rr if (r['n_reports']<=1)==(level=='at_most_one')]
            if sl:sparsity.append(sc.aggregate(sl,['prob','event','brier'],dict(model=m,history_reports=level)))
    for candidate in ('brier_pool','beta','equal_pool'):
        rr=sc.selected(sets[candidate],'natural')
        for control in ('selective','NCDSSM-NL'):
            base=sc.selected(sets[control],'natural')
            fields=['brier'] if candidate=='beta' else ['brier','crps','mae']
            pairs.append(sc.compare(rr,base,fields,dict(candidate=candidate,reference=control,sign='reference minus candidate')))
            for metric in fields[:2]:
                patients,idx=np.unique([r['pid'] for r in rr],return_inverse=True)
                assert [old.casekey(r) for r in rr]==[old.casekey(r) for r in base]
                deltas=np.array([b[metric]-r[metric] for b,r in zip(base,rr)])
                by_patient=np.bincount(idx,weights=sc.patient_weights(rr)*deltas)
                deleted=(by_patient.sum()-by_patient)/(len(patients)-1)
                influence.append(dict(candidate=candidate,reference=control,metric=metric,patients=len(patients),patients_improved=int((by_patient>0).sum()),
                                      leave_one_out_low=deleted.min(),leave_one_out_high=deleted.max()))
    save('同人评分',summary);save('患者配对差',pairs);save('风险高低分层',strata);save('按历史报告数',sparsity)
    save('种子评分',per_seed);save('逐人剔除敏感性',influence)
    decomposition=[]
    for seed,sa,na,pa in zip(old.SEEDS,runs['selective'],runs['NCDSSM-NL'],runs['brier_pool']):
        sr,nr,pr=(sc.selected(z,'natural') for z in (sa,na,pa))
        w=sc.patient_weights(sr);w/=w.sum()
        a=float(pool.ncd_weight)
        ds=np.array([x['prob']-z['prob'] for x,z in zip(sr,nr)])
        values=[w@np.array([r['brier'] for r in rows]) for rows in (sr,nr,pr)]
        diversity=a*(1-a)*(w@ds**2)
        linear=(1-a)*values[0]+a*values[1]
        assert abs(linear-diversity-values[2])<1e-12
        decomposition.append(dict(seed=seed,ncd_weight=a,weighted_mean_squared_disagreement=w@ds**2,
                                  linear_average_of_source_briers=linear,diversity_gain=diversity,pool_brier=values[2]))
    save('Brier差异分解',decomposition)
    foldout=[]
    with np.load(TMP/'oof-risk_PRIVATE.npz') as z:
        ev=np.array([r['y']>=3 for r in trkeys]).astype(float)
        for m in NAMES:
            assert z[m].shape==(3,len(ev))
            p=z[m].mean(0);b=((z[m]-ev)**2).mean(0)
            rr=sc.attach(trkeys,dict(prob=p,event=ev,brier=b))
            foldout.append(sc.aggregate(rr,['brier','prob','event'],dict(model=m,split='second-level cross-fit diagnostic')))
    save('训练折外诊断',foldout)
    audit=dict(fit=json.loads((TMP/'fitted.json').read_text()),reference_replay=replay,tail_match_error=max_tail,
               live_distribution_error=identity,train_eval_overlap_patients=0,
               head_sha256=hashlib.sha256((TMP/'risk-head.pt').read_bytes()).hexdigest(),
               crossfit=[json.loads((TMP/f'{k}-crossfit.json').read_text()) for k in range(3)])
    (OUT/'训练与推理核验.json').write_text(json.dumps(audit,indent=2),'utf8')
    for r in summary:
        if r['history']=='natural':print(r['model'],r['brier'],r.get('crps'),flush=True)
if __name__=='__main__':evaluate()
