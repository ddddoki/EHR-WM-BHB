"""Matched validation scores; enrollment, bootstrap and baseline outputs stay fixed."""
from collections import defaultdict
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_sparse_routing5_20261204'))
import score_five as old
from joint_score import common_draws,delta_energy
sc=old.sc
TMP=Path('tmp')/HERE.name
OUT=Path('现在的研究工作/实验结果')/HERE.name
OLDOUT=OUT.parent/'bhb_sparse_readout_rerun_20261204'
ORIG=Path('tmp/bhb_sparse_readout_rerun_20261204')

def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def primary():
    keys,data=sc.cat('inner_validation','B')
    y=data['y']
    models={}
    gains=defaultdict(dict)
    per_seed=[]
    for label in ('original','selective','candidate'):
        runs=[]
        for seed in old.SEEDS:
            file={'candidate':TMP/f'{seed}-new_PRIVATE.npz','selective':ORIG/f'{seed}-B-reference_PRIVATE.npz',
                  'original':old.RUN/f'{seed}-main--1-B_PRIVATE.npz'}[label]
            v=old.npz(file)
            a,r=(old.dist(v,t,y) for t in ('blind','read'))
            scores=old.coupled(a,r)
            gains[label][seed]=scores['gain_crps']
            rr=sc.attach(keys,scores)
            per_seed.append(sc.aggregate(sc.selected(rr,'natural'),['crps','brier','coverage90','gain_crps'],dict(model=label,seed=seed)))
            runs.append(rr)
        models[label]=sc.trial_mean(runs,list(scores))
    for m,ss in old.externals('B',keys).items():models[m]=sc.attach(keys,ss)
    comp=[]
    for seed in old.SEEDS:
        v=old.npz(sc.ROOT/f'{seed}-compact-D4-pre-B-inner_validation-pred_PRIVATE.npz')
        a,b=[sc.score_dist(dd,y) for dd in sc.condition(v,data['panel'])]
        scores=old.coupled(a,b)
        comp.append(sc.attach(keys,scores))
    models['compact-D4-pre']=sc.trial_mean(comp,list(scores))
    metrics=['blind_crps','crps','gain_crps','mae','brier','coverage90','width90','wis','prob']
    all_rows=[];pairs=[];strata=[]
    for label,rs in models.items():
        for mode in ('natural','mask','keep'):
            rr=sc.selected(rs,mode)
            all_rows.append(sc.aggregate(rr,[m for m in metrics if m in rr[0]],dict(model=label,history=mode)))
        rr=sc.selected(rs,'natural')
        if label!='candidate':
            pairs.append(sc.compare(sc.selected(models['candidate'],'natural'),rr,['crps','mae','brier','wis'],
                                    dict(reference=label,sign='reference minus candidate')))
        weights=sc.patient_weights(rr)
        for hi in (False,True):
            ix=np.asarray([r['y']>=3 for r in rr])==hi
            strata.append(dict(model=label,at_least_3=hi,targets=len({r['target'] for r,i in zip(rr,ix) if i}),
                  **{m:np.average([r[m] for r,i in zip(rr,ix) if i],weights=weights[ix]) for m in ('prob','brier','crps')}))
    save('血酮预测与基线',all_rows)
    save('患者配对差',pairs)
    save('实测高低值分层',strata)
    save('训练种子评分',per_seed)
    return models,gains,keys,data,all_rows

def joint(keys,data):
    info=json.loads((sc.ROOT/'cohort.json').read_text())
    sd=np.asarray(info['norm_sd']);runs=[]
    sets={'candidate':[],'selective':[]}
    audits=[]
    draws=common_draws()
    idx=np.array([r['mode']=='natural' for r in keys])
    sub=sc.selected(keys,'natural')
    weights=sc.patient_weights(sub);weights/=weights.sum()
    across=[]
    for seed in old.SEEDS:
        v=old.npz(ORIG/f'{seed}-B-reference_PRIVATE.npz')
        law=old.joint_arrays(v['pi'],v['xm'],v['L'][:,None],v['m'],v['beta'][:,None],v['sd'][:,None])
        exact=old.score_joint(law,data['y'],data['panel'],sd)
        extra=old.npz(TMP/f'{seed}-new_PRIVATE.npz')
        mc,delta=delta_energy(v,extra,data['y'],data['panel'],sd[1],draws)
        measured=mc[:,idx]@weights
        paired=delta[:,idx]@weights
        audits.append(dict(seed=seed,exact_control=exact['energy4'][idx]@weights,
                   control_abs_error=abs(measured.mean()-exact['energy4'][idx]@weights),
                   paired_mc_se=paired.std(ddof=1)/np.sqrt(len(draws)),sample_power=14,scrambles=len(draws)))
        assert audits[-1]['control_abs_error']<.003 and audits[-1]['paired_mc_se']<.002
        for label in sets:
            vec=dict(energy4=exact['energy4']+(delta.mean(0) if label=='candidate' else 0),panel_energy3=exact['panel_energy3'])
            sets[label].append(sc.attach(keys,vec))
        across.append(paired)
    means={k:sc.selected(sc.trial_mean(rs,['energy4','panel_energy3']),'natural') for k,rs in sets.items()}
    score=[sc.aggregate(v,['energy4','panel_energy3'],dict(model=m)) for m,v in means.items()]
    score.append(sc.compare(means['candidate'],means['selective'],['energy4','panel_energy3'],dict(model='selective minus candidate')))
    save('联合预测',score);save('联合分数积分验收',audits)
    return score

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    models,gains,keys,data,totals=primary()
    summary=[]
    for name in ('candidate','selective','NCDSSM-NL','original'):
        row=next(r for r in totals if r['model']==name and r['history']=='natural')
        print(name, 'read CRPS',row['crps'],'Brier',row['brier'],flush=True)
    energy=joint(keys,data)
    policies=defaultdict(list)
    old.policy_scores(policies,gains['candidate'])
    save('固定选报告规则',policies['Bench3_事前选报告'])
    prev=read(OLDOUT/'五项评测主表.csv')
    for r in prev:
        if r['model'] in ('selective','original','NCDSSM-NL','compact-D4-pre','GRU-D','MTGP','GraFITi','HealthArc') and r['selector'] in ('','main'):
            summary.append(r)
    def add(bench,metric,value,lo,hi,num,source):
        summary.append(dict(bench=bench,model='candidate',metric=metric,value=value,lo=lo,hi=hi,patients=num,source=source))
    b1=next(r for r in prev if r['bench']=='B1' and r['model']=='selective')
    add('B1','crps',b1['value'],b1['lo'],b1['hi'],b1['patients'],'same frozen A model')
    rr=next(r for r in totals if r['history']=='natural' and r['model']=='candidate')
    for bench,k in [('B2','gain_crps'),('B4','brier')]:add(bench,k,rr[k],rr[k+'_lo'],rr[k+'_hi'],rr['patients'],'direct')
    row=next(r for r in policies['Bench3_事前选报告'] if r['model']=='main')
    add('B3','gain_over_random',row['gain_over_random'],row['gain_lo'],row['gain_hi'],row['patients'],'frozen selector')
    row=next(r for r in energy if r['model']=='candidate')
    add('B5','energy4',row['energy4'],row['energy4_lo'],row['energy4_hi'],row['patients'],'paired Sobol control')
    save('五项评测',summary)
    kt,dt=sc.cat('train','B')
    assert not {r['pid'] for r in kt}&{r['pid'] for r in keys}
    done=np.zeros(len(kt),bool);cv={k:np.zeros(len(kt)) for k in ('crps','brier')}
    audits=[]
    for seed in old.SEEDS:
        with np.load(TMP/f'{seed}-oof_PRIVATE.npz') as z:
            i=z['rows'];assert not done[i].any();done[i]=True
            for k in cv:cv[k][i]=z[k]
        item=json.loads((TMP/f'{seed}-audit.json').read_text())
        item['checkpoint_sha256']=hashlib.sha256((TMP/f'{seed}-report.pt').read_bytes()).hexdigest()
        audits.append(item)
    assert done.all()
    rows=sc.attach(kt,cv)
    save('新模块训练折外评估',[sc.aggregate(sc.selected(rows,m),list(cv),dict(history=m,model='standalone expert',split='patient-out-of-fold train')) for m in ('natural','mask','keep')])
    (OUT/'训练与检查点.json').write_text(json.dumps(audits,indent=2),'utf8')

if __name__=='__main__':main()
