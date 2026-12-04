"""Construct evaluation arms from the signed cohort, with train-only normalization."""
from pathlib import Path
import sys,os
from collections import defaultdict, Counter
from datetime import datetime
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
PRIVATE=ROOT/'tmp/bhb_five'
STAGED=bool(os.environ.get('BHB_STAGED'))
if STAGED:PRIVATE=HERE
OUT=HERE/'aggregate' if STAGED else HERE.parents[3]/'实验结果'/HERE.name
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/'bhb_panel_replay_20261202'))
if STAGED:
    from staged_stats import patient_weights,estimate,patient_means
else:
    from replay import read_inputs,build_cases,ANALYTES,PANEL,patient_weights,estimate,patient_means

def hours(s,c):
    return (datetime.fromisoformat(s)-c).total_seconds()/3600

def assemble():
    if STAGED:
        import gzip,pickle
        with gzip.open(PRIVATE/"cases_PRIVATE.pgz","rb") as f:return pickle.load(f)
    data={}
    stats=[{} for _ in ANALYTES]
    for role in ('train','inner_validation'):
        windows,records=read_inputs(ROOT/'tmp/bhb_replay_20261202/verified_fold', role)
        rows=[]
        for w in windows:
            targets=[records[k] for k in w['target_record_ids'] if records[k]['analyte']=='bhb' and records[k]['value']>0 and records[k]['censoring']==0]
            if not targets:continue
            cutoff=datetime.fromisoformat(w['cutoff'])
            history=[records[k] for k in w['history_record_ids']]
            paired=any(r['analyte']=='bhb' for r in history)
            cases,_=build_cases([w],records)
            for mode in (('keep','mask') if paired else ('natural',)):
                grouped=defaultdict(lambda:[[] for _ in ANALYTES])
                for r in history:
                    if r['censoring'] or (mode=='mask' and r['analyte']=='bhb'):continue
                    j=ANALYTES.index(r['analyte']); val=r['value']
                    if j<2 and val<=0:continue
                    val=np.log(val) if j<2 else val
                    # Arrival clock used in all sequential models.
                    t=hours(r['available_time'],cutoff)
                    assert -72.001<=t<=0
                    grouped[t][j].append(val)
                    if role=='train':stats[j][r['record_id']]=val
                seq=[(t,tuple(float(np.mean(xs)) if xs else None for xs in v)) for t,v in sorted(grouped.items())]
                def row(task,arm,r,seq,origin=0,ps=None,px=None):
                    h=hours(r['sample_time'],cutoff)
                    rows.append(dict(task=task,arm=arm,pid=w['patient_id'],target=r['record_id'],win=w['cutoff'],mode=mode,
                        seq=tuple(seq),t=h,c=origin,y=float(r['value']),ps=ps,px=px))
                for r in targets:row('A','blind',r,seq)
                if cases:
                    case=cases[0]
                    r=records[case['target']]
                    ps,delay,_=case['visible'][-3:]
                    t=round(ps+delay,9); px=tuple(case['y'][:3])
                    assert 0<ps<=t+1e-8 and t<hours(r['sample_time'],cutoff)
                    row('B','blind',r,seq,t,ps,px)
                    row('B','read',r,seq+[(t,(None,None,*px))],t,ps,px)
        data[role]=rows
    train,valid=data.values()
    for rows,exp in ((train,(267,749,359,124,213,138)),(valid,(69,224,105,28,54,38))):
        counts=tuple(n for task in 'AB' for sub in [[r for r in rows if r['task']==task]] for n in (len({r['pid'] for r in sub}),len({(r['pid'],r['win']) for r in sub}),len({r['target'] for r in sub})))
        assert counts==exp,(counts,exp)
    assert not {r['pid'] for r in train}&{r['pid'] for r in valid}
    mu=np.array([np.mean(list(d.values())) for d in stats]); sd=np.array([max(.1,np.std(list(d.values()))) for d in stats])
    return train,valid,mu,sd

def raw_batch(rows,mu,sd):
    size=max(1,max(len(r['seq']) for r in rows))
    t=np.zeros((len(rows),size)); x=np.zeros((len(rows),size,5)); m=np.zeros_like(x)
    for i,r in enumerate(rows):
        for k,(stamp,vals) in enumerate(r['seq']):
            t[i,k]=stamp
            for j,v in enumerate(vals):
                if v is not None:
                    x[i,k,j]=(v-mu[j])/sd[j];m[i,k,j]=1
    return tuple(torch.tensor(a,dtype=torch.float32) for a in (t,x,m))

def fit_weights(rows):
    # Equal patients, then windows, then target records, then visibility variants.
    key=lambda r:(r['pid'],r['win'],r['target'])
    copies=Counter(map(key,rows))
    wins=Counter((p,w) for p,w,_ in copies)
    pats=Counter(p for p,w in wins)
    return np.array([1/(pats[r['pid']]*wins[r['pid'],r['win']]*copies[key(r)]) for r in rows])
if __name__=='__main__':
    train,val,mu,sd=assemble()
    print('Verified both cohorts.',len(train),len(val),max(len(r['seq']) for r in train+val))

