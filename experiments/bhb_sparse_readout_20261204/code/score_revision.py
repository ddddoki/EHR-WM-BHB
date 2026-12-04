"""Paired benchmarks for original, standalone readout, and selective A/B readout."""
import csv,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_sparse_routing5_20261204'))
import score_five as prev
sc=prev.sc;SEEDS=prev.SEEDS
TMP=Path('tmp')/HERE.name; OUT=Path('现在的研究工作/实验结果')/HERE.name
OLDOUT=OUT.parent/'bhb_sparse_routing5_20261204'
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def evaluate():
    OUT.mkdir(parents=True,exist_ok=True)
    info=json.loads((sc.ROOT/'cohort.json').read_text());sd=np.array(info['norm_sd'])
    tabs=defaultdict(list);cache={};gains=defaultdict(dict)
    ref_labels=['NCDSSM-NL','GRU-D','MTGP','HealthArc','GraFITi']
    for task in 'AB':
        keys,d=sc.cat('inner_validation',task);y=d['y'];by=[]
        for r,x in zip(keys,d['x']):
            r['reports']=len(set(x[x[:,1]>0,0]))
        for name in ('original','calibrated','selective'):
            runs=[]
            for seed in SEEDS:
                if name=='original':p=prev.RUN/f'{seed}-main--1-{task}_PRIVATE.npz'
                else:
                    tag='reference' if task=='B' and name=='selective' else 'updated'
                    p=TMP/f'{seed}-{task}-{tag}_PRIVATE.npz'
                v=prev.npz(p);a=prev.dist(v,'blind',y);e=prev.dist(v,'read',y)
                scores=a if task=='A' else prev.coupled(a,e)
                if task=='B':
                    scores.update(blind_brier=a['brier'],blind_cov90=a['coverage90'])
                    law=prev.joint_arrays(v['pi'],v['xm'],v['L'][:,None],v['m'],v['beta'][:,None],v['sd'][:,None])
                    scores.update(prev.score_joint(law,y,d['panel'],sd));gains[name][seed]=scores['gain_crps']
                    if name!='original':
                        x1,x2=prev.independent_checks(law,d['panel'],y,scores,v);tabs['数值验收'].append(dict(model=name,seed=seed,post_error=x1,mc_crps_abs_error=x2))
                rows=sc.attach(keys,scores);runs.append(rows)
                sub=sc.selected(rows,'all_mask' if task=='A' else 'natural')
                fields=['crps','mae','brier','coverage90','wis']+(['gain_crps','energy4','panel_energy3'] if task=='B' else [])
                tabs['训练种子评分'].append(sc.aggregate(sub,fields,dict(model=name,task=task,seed=seed)))
            avg=sc.trial_mean(runs,list(scores));cache[name,task]=avg
            for mode in (('all_mask','natural','mask','keep') if task=='A' else ('natural','mask','keep')):
                sub=sc.selected(avg,mode)
                if task=='A':
                    for strata in ('all','1','2','3+'):
                        sl=[r for r in sub if strata=='all' or (strata=='3+' and r['reports']>=3) or str(r['reports'])==strata]
                        if sl:tabs['读前及稀疏分层'].append(sc.aggregate(sl,['mae','crps','brier','coverage90','width90','below90','above90','wis'],dict(model=name,history=mode,reports=strata)))
                else:
                    tabs['读报告与校准'].append(sc.aggregate(sub,['blind_crps','crps','gain_crps','mae','gain_mae','brier','coverage90','width90','below90','above90','wis','prob','event','energy4','panel_energy3'],dict(model=name,history=mode)))
        for model,v in prev.externals(task,keys).items():cache[model,task]=sc.attach(keys,v)
        compact=[]
        for seed in SEEDS:
            v=prev.npz(sc.ROOT/f'{seed}-compact-D4-pre-{task}-inner_validation-pred_PRIVATE.npz')
            a,e=[sc.score_dist(dd,y) for dd in sc.condition(v,d['panel'])]
            vv=a if task=='A' else prev.coupled(a,e)
            if task=='B':
                law=prev.joint_arrays(np.full_like(v['ym'],1/v['ym'].shape[1]),v['xm'],v['L'],v['ym'],v['beta'],v['s'])
                vv.update(prev.score_joint(law,y,d['panel'],sd))
            compact.append(sc.attach(keys,vv))
        cache['compact-D4-pre',task]=sc.trial_mean(compact,list(vv))
        if task=='B':
            joint=sc.read(prev.RUN/'jointbase_PRIVATE.gz');mu=np.array(info['norm_mu']);si=sd[[2,3,4,1]].copy();si[3]=1;loc=mu[[2,3,4,1]].copy();loc[3]=0
            for m,mp in joint.items():
                x,c=map(np.asarray,zip(*(mp[prev.casekey(r)] for r in keys)))
                law=np.ones((len(keys),1)),((x-loc)/si)[:,None],(c/si[:,None]/si[None,:])[:,None]
                v=prev.score_joint(law,y,d['panel'],sd)
                for i,r in enumerate(cache[m,task]):r.update({k:z[i] for k,z in v.items()})
        for mode in (('all_mask','natural') if task=='A' else ('natural',)):
            for name in ('original','calibrated','selective','compact-D4-pre',*ref_labels):
                sub=sc.selected(cache[name,task],mode)
                fields=[k for k in ('crps','mae','gain_crps','brier','coverage90','width90','wis','energy4','panel_energy3') if k in sub[0]]
                tabs['同人基线总表'].append(sc.aggregate(sub,fields,dict(model=name,task=task,history=mode)))
                if name=='selective':continue
                cand=sc.selected(cache['selective',task],mode)
                fields=[k for k in ('crps','mae','brier','wis','energy4','panel_energy3') if k in sub[0]]
                tabs['配对误差改善'].append(sc.compare(cand,sub,fields,dict(reference=name,task=task,history=mode,sign='reference minus selective')))
            if task=='B':
                raw=sc.selected(cache['original',task],mode);cand=sc.selected(cache['selective',task],mode)
                for k in ('gain_crps','coverage90'):
                    tabs['配对附加差'].append(sc.compare(raw,cand,[k],dict(metric=k,sign='selective minus original')))
    for name,values in gains.items():
        policy=defaultdict(list);prev.policy_scores(policy,values)
        tabs['冻结规则的选报告收益'].extend(dict(r,forecaster=name) for r in policy['Bench3_事前选报告'])
    for name,rows in tabs.items():save(name,rows)
    return tabs
if __name__=='__main__':evaluate()

