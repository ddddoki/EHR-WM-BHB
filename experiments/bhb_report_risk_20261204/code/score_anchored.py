"""Evaluate the fixed-marginal update and merge it into the same matched scorecard."""
from collections import defaultdict
import gzip
import json
import pickle
from pathlib import Path
import numpy as np
from score_report import TMP,OUT,ORIG,sc,old,save,read

def append_rows(name,new,key,value):
    source=read(OUT/(name+'.csv'))
    save(name,[r for r in source if r.get(key)!=value]+new)

def eval_anchored():
    keys,d=sc.cat('inner_validation','B')
    y=d['y'];sd=np.array(json.loads((sc.ROOT/'cohort.json').read_text())['norm_sd'])
    all_models={}
    updates={}
    seedrows=[]
    energy={}
    for label in ('selective','candidate','anchored'):
        runs=[];joints=[]
        for seed in old.SEEDS:
            f={'selective':ORIG/f'{seed}-B-reference_PRIVATE.npz','candidate':TMP/f'{seed}-new_PRIVATE.npz','anchored':TMP/f'{seed}-anchored_PRIVATE.npz'}[label]
            p=old.npz(f)
            a,e=[old.dist(p,arm,y) for arm in ('blind','read')]
            sv=old.coupled(a,e)
            runs.append(sc.attach(keys,sv))
            if label!='candidate':
                law=old.joint_arrays(p['pi'],p['xm'],p['L'][:,None],p['m'],p['beta'][:,None],p['sd'][:,None])
                js=old.score_joint(law,y,d['panel'],sd)
                joints.append(sc.attach(keys,js))
            if label=='anchored':
                updates[seed]=sv['gain_crps']
                post_err,mc_err=old.independent_checks(law,d['panel'],y,sv,p)
                assert post_err<1e-8
                rr=sc.aggregate(sc.selected(runs[-1],'natural'),['crps','brier','coverage90','gain_crps'],dict(model=label,seed=seed))
                seedrows.append(dict(rr,posterior_max_error=post_err,mc_crps_abs_error=mc_err))
        all_models[label]=sc.trial_mean(runs,list(sv))
        if joints:energy[label]=sc.selected(sc.trial_mean(joints,list(js)),'natural')
    for m,sv in old.externals('B',keys).items():
        all_models[m]=sc.attach(keys,sv)
    # Include older fixed D4 and compact D4 with the exact same patients.
    for label in ('original','compact-D4-pre'):
        runs=[]
        for seed in old.SEEDS:
            if label=='original':
                p=old.npz(old.RUN/f'{seed}-main--1-B_PRIVATE.npz')
                a,e=(old.dist(p,arm,y) for arm in ('blind','read'))
            else:
                p=old.npz(sc.ROOT/f'{seed}-compact-D4-pre-B-inner_validation-pred_PRIVATE.npz')
                a,e=[sc.score_dist(z,y) for z in sc.condition(p,d['panel'])]
            sv=old.coupled(a,e);runs.append(sc.attach(keys,sv))
        all_models[label]=sc.trial_mean(runs,list(sv))
    totals=[]
    for mode in ('natural','mask','keep'):
        rows=sc.selected(all_models['anchored'],mode)
        totals.append(sc.aggregate(rows,['blind_crps','crps','gain_crps','mae','brier','coverage90','width90','wis','prob'],dict(model='anchored',history=mode)))
    append_rows('血酮预测与基线',totals,'model','anchored')
    rows=sc.selected(all_models['anchored'],'natural')
    pairs=[sc.compare(rows,sc.selected(v,'natural'),['crps','mae','brier','wis'],dict(reference=k,sign='reference minus anchored')) for k,v in all_models.items() if k!='anchored']
    save('保持读前分布的患者配对差',pairs)
    # Show how the two endpoint comparisons change if any one patient is omitted.
    wt=sc.patient_weights(rows)
    patients,idx=np.unique([r['pid'] for r in rows],return_inverse=True)
    sensitivity=[]
    for label in ('selective','NCDSSM-NL'):
        ref={old.casekey(r):r for r in sc.selected(all_models[label],'natural')}
        improvements=[]
        for m in ('crps','brier'):
            difference=np.array([ref[old.casekey(r)][m]-r[m] for r in rows])
            per_person=np.bincount(idx,weights=wt*difference,minlength=len(patients))
            loo=(per_person.sum()-per_person)/(len(patients)-1)
            improvements.append(per_person)
            sensitivity.append(dict(reference=label,metric=m,patients=len(patients),improved=int((per_person>0).sum()),
                                    tied=int(np.isclose(per_person,0,rtol=0,atol=1e-12).sum()),min_leave_one_out_gain=loo.min(),max_leave_one_out_gain=loo.max()))
        sensitivity.append(dict(reference=label,metric='both',patients=len(patients),improved=int(((improvements[0]>0)&(improvements[1]>0)).sum())))
    save('患者敏感性',sensitivity)
    weights=sc.patient_weights(rows);strata=[]
    for is_high in (False,True):
        mask=np.array([r['y']>=3 for r in rows])==is_high
        strata.append(dict(model='anchored',at_least_3=is_high,targets=len({r['target'] for r,k in zip(rows,mask) if k}),
            **{m:np.average([r[m] for r,k in zip(rows,mask) if k],weights=weights[mask]) for m in ('prob','brier','crps')}))
    append_rows('实测高低值分层',strata,'model','anchored')
    append_rows('训练种子评分',seedrows,'model','anchored')
    ej=sc.aggregate(energy['anchored'],['energy4','panel_energy3'],dict(model='anchored'))
    save('保持读前分布的联合预测',[ej,sc.compare(energy['anchored'],energy['selective'],['energy4','panel_energy3'],dict(model='selective minus anchored'))])
    pol=defaultdict(list);old.policy_scores(pol,updates)
    save('保持读前分布的选报告收益',pol['Bench3_事前选报告'])
    policies=next(r for r in pol['Bench3_事前选报告'] if r['model']=='main')
    benches=read(OUT/'五项评测.csv')
    b1=next(r for r in benches if r['model']=='selective' and r['bench']=='B1')
    new=[]
    def add(bench,k,row,lo=None,hi=None):
        new.append(dict(bench=bench,task='A' if bench=='B1' else 'B',history='all_mask' if bench=='B1' else 'natural',
                        model='anchored',metric=k,value=row[k],lo=row[lo or k+'_lo'],hi=row[hi or k+'_hi'],patients=row['patients']))
    new.append(dict(b1,model='anchored',source='same frozen A'))
    add('B2','gain_crps',totals[0])
    add('B3','gain_over_random',policies,'gain_lo','gain_hi')
    add('B4','brier',totals[0])
    add('B5','energy4',ej)
    append_rows('五项评测',new,'model','anchored')

def train_audit():
    keys,_=sc.cat('train','B')
    groups=[]
    for seed in old.SEEDS:
        with np.load(TMP/f'{seed}-anchored-oof_PRIVATE.npz') as z:vals={k:z[k] for k in z.files}
        groups.append(sc.attach(keys,vals))
    av=sc.trial_mean(groups,list(vals))
    save('保持读前分布的训练折外诊断',[sc.aggregate(sc.selected(av,m),list(vals),dict(history=m)) for m in ('natural','mask','keep')])
    with gzip.open(Path('tmp/bhb_five/cases_PRIVATE.pgz'),'rb') as f:
        ds=pickle.load(f)
    test=next(r for r in ds[1] if r['task']=='B' and r['arm']=='blind')
    arc=next(r for r in json.loads(Path('tmp/bhb_five/NCDSSM-NL-B-pred_PRIVATE.json').read_bytes()) if r['arm']=='blind' and old.casekey(r)==old.casekey(test))
    audit=[]
    for k in range(3):
        row=json.loads((TMP/f'ncd-fold{k}_PRIVATE.json').read_text())
        m,s=row.pop('check_mean_sd')
        v=sc.score_dist((np.ones((1,1)),np.array([[m]]),np.array([[s]])),np.array([test['y']]))['crps'][0]
        row['frozen_runtime_archive_crps_abs_error']=abs(v-arc['crps'])
        assert row['frozen_runtime_archive_crps_abs_error']<2e-4
        audit.append(row)
    out=dict(reference_folds=audit,readouts=[json.loads((TMP/f'{s}-anchored-audit.json').read_text()) for s in old.SEEDS])
    (OUT/'保持读前分布的训练验收.json').write_text(json.dumps(out,indent=2),'utf8')
if __name__=='__main__':
    eval_anchored()
    train_audit()
