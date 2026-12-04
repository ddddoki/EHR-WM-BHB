"""Same-patient five-bench scores; fixed forecast for all acquisition policies."""
from collections import defaultdict
import csv
import gzip
import json
import pickle
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import torch
from fit_circuits import key,cases,SEEDS

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_sparse_routing5_20261204'))
import score_five as old
sc=old.sc
OUT=Path('现在的研究工作/实验结果')/HERE.name
DATA=Path('tmp')/HERE.name/'products'
CASE=Path('tmp/bhb_five/cases_PRIVATE.pgz')
READOUT=Path('tmp/bhb_sparse_readout_rerun_20261204')

def load_scores(seed,task,role):
    with gzip.open(DATA/f'{seed}-{task}-{role}-score_PRIVATE.gz','rb') as f:return pickle.load(f)

def old_scores(seed,task,data):
    suffix='updated' if task=='A' else 'reference'
    z=old.npz(READOUT/f'{seed}-{task}-{suffix}_PRIVATE.npz')
    a=old.dist(z,'blind',data['y'])
    if task=='A':return a
    b=old.coupled(a,old.dist(z,'read',data['y']))
    normalization=np.array(json.loads((sc.ROOT/'cohort.json').read_text())['norm_sd'])
    law=old.joint_arrays(z['pi'],z['xm'],z['L'][:,None],z['m'],z['beta'][:,None],z['sd'][:,None])
    b.update(old.score_joint(law,data['y'],data['panel'],normalization))
    return b

def save(name,rows):
    assert rows
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def triple(x):
    return dict(mean=x[0],lo=np.quantile(x[1:],.025),hi=np.quantile(x[1:],.975))

def policy(tables,circuit,ref):
    tr,va,*_=cases(CASE,'B')
    tr_idx,va_idx=[sc.bykey(r) for r in (tr,va)]
    tk,_=sc.cat('train','B');vk,_=sc.cat('inner_validation','B')
    gp=old.gp_joint(torch.load('tmp/bhb_five/MTGP-B.pt',map_location='cpu',weights_only=True))
    def gp_value(row):
        mean,cov=gp(row);var=cov[-1,-1];cond=var-cov[-1,:3]@np.linalg.solve(cov[:3,:3],cov[:3,-1])
        return 2*np.exp(mean[-1]+.5*var)*(ndtr(-np.sqrt(cond/2))-ndtr(-np.sqrt(var/2)))
    gp_maps=[{k:gp_value(r) for k,r in idx.items()} for idx in (tr_idx,va_idx)]
    ids=[np.array([r['mode']=='natural' for r in rr]) for rr in (tk,vk)]
    t,v=[sc.selected(rr,'natural') for rr in (tk,vk)]
    wt=sc.patient_weights(t);wt/=wt.sum()
    wv=sc.patient_weights(v)
    patients,inv=np.unique([r['pid'] for r in v],return_inverse=True)
    n=len(patients);draws=np.random.default_rng(20261204).integers(n,size=(4000,n))
    patient_counts=np.vstack([np.ones(n),np.stack([np.bincount(row,minlength=n) for row in draws])])
    weights=patient_counts[:,inv]*wv[None,:]/n
    np.testing.assert_allclose(weights.sum(1),1.)
    estimates=defaultdict(list)
    for seed in SEEDS:
        e=np.load(DATA/f'{seed}-EDDI_PRIVATE.npz')
        em=[dict(zip(map(tuple,e[s+'_keys']),e[s])) for s in ('train','val')]
        eh=[dict(zip(map(tuple,e[s+'_keys']),e[s+'_half'])) for s in ('train','val')]
        cmap=[load_scores(seed,'B',s) for s in ('train','val')]
        scores={}
        for name,maps in [('EDDI',em),('EDDI_512',eh),('MTGP',gp_maps)]:
            scores[name]=[np.array([mp[key(r)] for r in rr]) for mp,rr in zip(maps,(t,v))]
        for name,field in [('CircuITS','value'),('CircuITS_4096','value_half')]:
            scores[name]=[np.array([m[key(r)][field] for r in rr]) for m,rr in zip(cmap,(t,v))]
        z=old.npz(old.RUN/f'{seed}-policy_PRIVATE.npz')
        for name,k in [('原主选择器','main'),('S3','s3')]:
            scores[name]=[z[s+'_'+k][ix] for s,ix in zip(('train','val'),ids)]
        scores['短时距']=[-np.array([r['gap'] for r in rr]) for rr in (t,v)]
        scores['随机']=[np.zeros(len(k)) for k in (t,v)]
        for forecaster,gain in [('冻结修订版',ref[seed]),('CircuITS自身',circuit[seed])]:
            dv=np.array([gain[key(r)] for r in v]);actual=weights@dv
            for model,(training,pred) in scores.items():
                if forecaster=='CircuITS自身' and model not in ('CircuITS','随机'):continue
                idx=np.argsort(training,kind='stable')
                threshold=training[idx[min(np.searchsorted(wt[idx].cumsum(),.5),len(idx)-1)]]
                for protocol in ('训练中位数','同预算50%'):
                    if model=='随机':
                        rate=np.full(len(weights),.5);benefit=.5*actual
                    elif protocol=='训练中位数':
                        use=pred>=threshold if model=='短时距' else pred>threshold
                        rate=weights@use;benefit=weights@(use*dv)
                    else:
                        # A label-blind batch ranking; fractional boundary represents random tie-breaking.
                        values,grp=np.unique(-pred,return_inverse=True)
                        membership=np.eye(len(values))[grp];mass=weights@membership
                        previous=np.cumsum(mass,axis=1)-mass
                        fraction=np.clip((.5-previous)/np.maximum(1e-15,mass),0,1)
                        used=weights*fraction[:,grp];rate=used.sum(1)
                        np.testing.assert_allclose(rate,.5,atol=1e-12);benefit=used@dv
                    over=benefit-rate*actual
                    estimates[forecaster,protocol,model].append((rate,actual,benefit,over))
                    tables['选报告分种子'].append(dict(seed=seed,forecaster=forecaster,protocol=protocol,model=model,
                        patients=n,read_rate=rate[0],gain_over_random=over[0],train_threshold=threshold if model!='随机' and protocol=='训练中位数' else None))
    for (forecaster,protocol,model),items in estimates.items():
        rate,actual,benefit,effect=np.array(items).mean(0)
        info=dict(forecaster=forecaster,protocol=protocol,model=model,patients=n,targets=len({r['target'] for r in v}),windows_targets=len(v),
                  read_rate=rate[0],always_read_gain=actual[0],policy_gain=benefit[0])
        for k,value in triple(effect).items():info['gain_over_random_'+k]=value
        other=estimates.get((forecaster,protocol,'原主选择器'))
        if other:
            for k,value in triple(effect-np.array(other).mean(0)[3]).items():info['gain_minus_main_'+k]=value
        tables['Bench3_事前选择报告'].append(info)

def main():
    OUT.mkdir(parents=True,exist_ok=True);tables=defaultdict(list);cr_gain={};ref_gain={}
    with Path('tmp/bhb_replay_20261202/verified_fold/inner_validation/records_PRIVATE.jsonl').open(encoding='utf8') as f:
        specs={r['record_id']:r['specimen_id'] for r in map(json.loads,f) if r['analyte']=='bhb'}
    for task in 'AB':
        keys,d=sc.cat('inner_validation',task);runs=[];base=[];modes=('all_mask','natural','mask','keep') if task=='A' else ('natural','mask','keep')
        for r,x in zip(keys,d['x']):r['reports']=len(set(x[x[:,1]>0,0]))
        for seed in SEEDS:
            mp=load_scores(seed,task,'val');assert set(mp)==set(map(key,keys))
            rows=[dict(r,**mp[key(r)]) for r in keys];runs.append(rows)
            original=old_scores(seed,task,d);base.append(sc.attach(keys,original))
            metrics=['crps','mae','coverage90','width90','brier','wis']
            if task=='B':
                metrics+=['gain_crps','energy4','panel_energy3']
                cr_gain[seed]={key(r):r['gain_crps'] for r in rows}
                ref_gain[seed]=dict(zip(map(key,keys),original['gain_crps']))
                fields=['value','value_half','energy4','energy4_half','panel_energy3','panel_energy3_half','bayes_mean_error','posterior_shift']
                tables['数值复核'].append(sc.aggregate(sc.selected(rows,'natural'),fields,dict(model='CircuITS',seed=seed)))
            tables['预测分种子'].append(sc.aggregate(sc.selected(rows,modes[0]),metrics,dict(model='CircuITS',seed=seed,task=task)))
        avg=sc.trial_mean(runs,list(mp[key(keys[0])]))
        ref=sc.trial_mean(base,list(original))
        for mode in modes:
            sub=sc.selected(avg,mode);label=dict(model='CircuITS',task=task,history=mode)
            tables['预测与概率区间'].append(sc.aggregate(sub,['mae','crps','wis','brier']+
                     [f'{k}{j}' for j in (50,80,90) for k in ('coverage','width','below','above')],label))
            f=['crps','mae','brier','wis']+(['gain_crps','energy4','panel_energy3'] if task=='B' else [])
            tables['与修订版配对差'].append(sc.compare(sub,sc.selected(ref,mode),f,dict(label,sign='修订版减CircuITS')))
            if task=='A':
                for level in ('all','1','2','3+'):
                    block=[r for r in sub if level=='all' or str(r['reports'])==level or level=='3+' and r['reports']>=3]
                    if block:tables['Bench1_稀疏读前'].append(sc.aggregate(block,['crps','mae','wis'],dict(label,reports=level)))
                pairs=[sc.trajectory(sc.selected(rows,mode),specs) for rows in runs]
                if pairs[0]:
                    group=pairs[0]
                    for i,row in enumerate(group):
                        for k in ('change_mae','gain','direction'):row[k]=float(np.mean([pp[i][k] for pp in pairs]))
                    line=sc.aggregate(group,['change_mae','gain','persistence_mae'],label)
                    nz=[r for r in group if r['non_tie']]
                    if nz:line['direction']=sc.aggregate(nz,['direction'],label)['direction']
                    tables['双终点变化'].append(line)
            else:
                tables['Bench2_读报告'].append(sc.aggregate(sub,['blind_crps','crps','gain_crps','blind_mae','mae','gain_mae','gain_brier','gain_wis'],label))
                risk=sc.aggregate(sub,['brier','coverage90','width90','wis','prob','event'],label)
                rank=[dict(r,prob=np.mean([rr[i]['prob'] for rr in runs])) for i,r in enumerate(avg)]
                risk['auroc'],risk['average_precision']=sc.risk_ranking(sc.selected(rank,mode))
                risk['positive_patients']=len({r['pid'] for r in sub if r['event']});tables['Bench4_风险与校准'].append(risk)
                tables['Bench5_联合分布'].append(sc.aggregate(sub,['energy4','panel_energy3'],label))
        kept={key(r)[:3]:r for r in sc.selected(avg,'keep')}
        masked=sc.selected(avg,'mask')
        tables['同人历史遮挡'].append(sc.aggregate([dict(r,mask_minus_keep_mae=r['mae']-kept[key(r)[:3]]['mae'],
            mask_minus_keep_crps=r['crps']-kept[key(r)[:3]]['crps']) for r in masked],['mask_minus_keep_mae','mask_minus_keep_crps'],dict(task=task,model='CircuITS')))
    policy(tables,cr_gain,ref_gain)
    for name,rows in tables.items():save(name,rows)
    print('Wrote',len(tables),'verified aggregate tables.')

if __name__=='__main__':main()
