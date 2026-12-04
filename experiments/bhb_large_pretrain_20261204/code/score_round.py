"""Nine benchmark scorecards. Aggregation is endpoint nested within patient."""
import csv,gzip,json,math,pickle,sys
from itertools import product
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import ndtr,logsumexp
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_multibench_v2_20261204'))
import score as v2
from score import aggregate,patient_weights,trajectory,risk_ranking
from report_value import summary as policy
ROOT=Path('tmp')/HERE.name;OUT=Path('现在的研究工作/实验结果')/HERE.name
SEEDS=[1204,4921,7351]
CONFIG=[(s,g,i) for s in ('large','compact') for g in (('S1','G4','D4') if s=='large' else ('D4',)) for i in ('scratch','pre')]
if all((ROOT/f'{seed}-large-D4-pre20-B-inner_validation-diag_PRIVATE.npz').is_file() for seed in SEEDS):
    CONFIG.append(('large','D4','pre20'))
def read(f):
    with gzip.open(f,'rb') as h:return pickle.load(h)
def load_np(f):
    with np.load(f) as d:return {k:d[k].astype('d') for k in d.files}
def save(name,rr):
    fields=list(dict.fromkeys(k for r in rr for k in r))
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rr)
def selected(rows,mode):
    return [r for r in rows if r['mode']==mode or (mode=='all_mask' and r['mode']!='keep')]
def trial_mean(groups,metrics):
    out=[]
    for records in zip(*groups,strict=True):
        r=dict(records[0])
        assert all((z['pid'],z['win'],z['target'],z['mode'])==(r['pid'],r['win'],r['target'],r['mode']) for z in records)
        r.update({k:np.mean([v[k] for v in records]) for k in metrics});out.append(r)
    return out
def attach(rows,values):
    return [dict(r,**{k:v[i] for k,v in values.items()}) for i,r in enumerate(rows)]
def condition(p,x):
    mu,L,m,b,s=(p[k] for k in ('xm','L','ym','beta','s'))
    z=np.linalg.solve(L,(x[:,None]-mu)[...,None])[...,0]
    lp=-.5*(z*z).sum(-1)-np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)
    return (np.full_like(m,1/m.shape[1]),m,np.sqrt(s*s+(b*b).sum(-1))),(np.exp(lp-logsumexp(lp,axis=1,keepdims=True)),m+(b*z).sum(-1),s)
def compress(p):
    x,L,m,b,s=(p[k] for k in ('xm','L','ym','beta','s'));dx=x-x.mean(1,keepdims=True);dm=m-m.mean(1,keepdims=True)
    cov=(L@L.transpose(0,1,3,2)+dx[:,:,:,None]*dx[:,:,None,:]).mean(1,keepdims=True)
    fac=np.linalg.cholesky(cov)
    cross=((L@b[...,None])[...,0]+dx*dm[...,None]).mean(1,keepdims=True)
    beta=np.linalg.solve(fac,cross[...,None])[...,0]
    var=(s*s+(b*b).sum(-1)+dm*dm).mean(1,keepdims=True)-(beta*beta).sum(-1)
    assert var.min()>0
    return dict(xm=x.mean(1,keepdims=True),L=fac,ym=m.mean(1,keepdims=True),beta=beta,s=np.sqrt(var))
def score_dist(d,y):
    w,m,s=d;assert np.isfinite(w).all() and np.min(s)>0
    np.testing.assert_allclose(w.sum(1),1,atol=1e-7)
    e=np.exp(m+.5*s*s);z=(np.log(y)[:,None]-m)/s
    rij=np.sqrt(s[:,:,None]**2+s[:,None,:]**2)
    ab=e[:,:,None]*ndtr((m[:,None,:]-m[:,:,None]-s[:,:,None]**2)/rij)
    crps=(w*(y[:,None]*(2*ndtr(z)-1)-2*e*ndtr(z-s))).sum(1)+2*(w[:,:,None]*w[:,None,:]*ab).sum((1,2))
    assert crps.min()>-1e-7
    levels=np.array([.05,.1,.25,.5,.75,.9,.95])
    lo=np.broadcast_to((m-12*s).min(1)[:,None],(len(y),7)).copy()
    hi=np.broadcast_to((m+12*s).max(1)[:,None],lo.shape).copy()
    for _ in range(42):
        mid=(lo+hi)*.5
        less=(w[:,None]*ndtr((mid[:,:,None]-m[:,None])/s[:,None])).sum(-1)<levels
        lo=np.where(less,mid,lo);hi=np.where(less,hi,mid)
    q=np.exp((lo+hi)*.5);med=q[:,3];prob=(w*ndtr((m-math.log(3))/s)).sum(1)
    event=(y>=3).astype(float);mae=abs(med-y);wis=.5*mae
    result=dict(crps=crps,median=med,mae=mae,mean_square=((w*e).sum(1)-y)**2,bias=(w*e).sum(1)-y,prob=prob,event=event,brier=(prob-event)**2,calibration_bias=prob-event)
    for lv,alpha,i,j in [(50,.5,2,4),(80,.2,1,5),(90,.1,0,6)]:
        a,b=q[:,i],q[:,j];width=b-a
        result.update({'coverage'+str(lv):((y>=a)&(y<=b)).astype(float),'width'+str(lv):width,'below'+str(lv):(y<a).astype(float),'above'+str(lv):(y>b).astype(float)})
        wis+=alpha/2*width+np.maximum(a-y,0)+np.maximum(y-b,0)
    result['wis']=wis/3.5
    return result
def cat(split,task):
    keys=read(ROOT/f'{split}-{task}-keys_PRIVATE.gz')
    original=read(Path('tmp/bhb_five/cases_PRIVATE.pgz'))[0 if split=='train' else 1]
    official=bykey([r for r in original if r['task']==task and r['arm']=='blind'])
    assert set(official)==set(bykey(keys))
    d=load_np(ROOT/f'{split}-{task}.npz');rows=[]
    for i,r in enumerate(keys):
        z=official[r['pid'],r['win'],r['target'],r['mode']]
        assert np.isclose(z['y'],d['y'][i]) and np.isclose(z['t'],12*d['q'][i,0])
        rows.append(dict(r,t=z['t'],y=z['y'],gap=z['t']-z['c']))
    d['y']=np.array([r['y'] for r in rows])
    return rows,d
def bykey(rows):return {(r['pid'],r['win'],r['target'],r['mode']):r for r in rows}
def compare(a,b,metrics,tag):
    base=bykey(b);assert set(bykey(a))==set(base) and len(a)==len(b)
    diff=[dict(r,**{k+'_gain':base[key][k]-r[k] for k in metrics}) for key,r in bykey(a).items()]
    return aggregate(diff,[k+'_gain' for k in metrics],tag)
def cutoff(rows,k):
    vals=np.array([r[k] for r in rows]);w=patient_weights(rows);idx=vals.argsort()
    return vals[idx[np.searchsorted(w[idx].cumsum(),w.sum()/2)]]
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sets={(role,task):cat(role,task) for role in ('train','inner_validation') for task in 'AB'}
    specs={}
    with Path('tmp/bhb_replay_20261202/verified_fold/inner_validation/records_PRIVATE.jsonl').open(encoding='utf8') as f:
        for r in map(json.loads,f):
            if r['analyte']=='bhb':specs[r['record_id']]=r['specimen_id']
    results=defaultdict(list);cache={};all_metrics=None
    norma=np.array(json.loads((ROOT/'cohort.json').read_text())['norm_sd'][2:])
    escale=norma/np.array([7.626295566558838,9.085354804992676,5.55139684677124])
    for size,g,init in CONFIG:
        label=f'{size}-{g}-{init}';cfg=dict(size=size,geometry=g,initialization=init,model=label)
        for task in 'AB':
            keys,data=sets['inner_validation',task];tk,td=sets['train',task]
            modes=['all_mask','natural','mask','keep'] if task=='A' else ['natural','mask','keep']
            arms=['blind'] if task=='A' else ['blind','read']
            seeds=defaultdict(list);diag_byseed=[];traj=defaultdict(list);pol=defaultdict(list);compressed=[]
            for seed in SEEDS:
                stem=f'{seed}-{label}-{task}';param=load_np(ROOT/(stem+'-inner_validation-pred_PRIVATE.npz'))
                dists=condition(param,data['panel'])
                if task=='B':
                    diag=load_np(ROOT/(stem+'-inner_validation-diag_PRIVATE.npz'));trdiag=load_np(ROOT/(stem+'-train-diag_PRIVATE.npz'))
                    diag_byseed.append(diag)
                for arm,d in zip(arms,dists):
                    vals=score_dist(d,data['y']);all_metrics=list(vals)
                    if task=='B':np.testing.assert_allclose(vals['crps'],diag['exact_'+arm],atol=2e-6,rtol=2e-6)
                    parsed=attach(keys,vals);seeds[arm].append(parsed)
                    for mode in modes:
                        sub=selected(parsed,mode)
                        t=dict(cfg,seed=seed,task=task,arm=arm,history=mode)
                        results['三训练种子独立评分'].append(aggregate(sub,['crps','mae','brier','wis','coverage90','width90'],t))
                        if task=='A':traj[mode].append(v2.trajectory(sub,specs))
                if task=='B':
                    if g=='D4':
                        c=score_dist(condition(compress(param),data['panel'])[1],data['y'])
                        compressed.append(attach(keys,c))
                    actual=np.array([r['crps'] for r in seeds['blind'][-1]])-np.array([r['crps'] for r in seeds['read'][-1]])
                    vset=attach(keys,dict(V=(diag['V_4096_0']+diag['V_4096_1'])/2,delta=actual))
                    tset=attach(tk,dict(V=(trdiag['V_4096_0']+trdiag['V_4096_1'])/2))
                    for mode in modes:
                        for field in ('V','gap'):
                            rows=selected(vset,mode);th=cutoff(selected(tset,mode),field)
                            rule=policy(rows,th,field)
                            pol[mode,field].append([dict(r,V=r['V'],delta=r['delta'],select=r['selected'],gain=r['selected_gain']) for r in rows])
                            results['C_规则种子'].append(dict(cfg,seed=seed,history=mode,rule=field,**rule))
                    # MC reruns of the same frozen conditional disribution.
                    for n in (1024,65536,1048576):
                        for mode in modes:
                            mask=np.array([r['mode']==mode for r in keys]);sub=selected(keys,mode);ww=patient_weights(sub);ww/=ww.sum()
                            emp=np.array([(diag[f'blind_{n}_{i}']-diag[f'read_{n}_{i}'])[mask]@ww for i in range(8)])
                            exact=actual[mask]@ww;ee=diag[f'ess_{n}'][mask]
                            results['I_数值稳定性'].append(dict(cfg,history=mode,seed=seed,paths=n,replicates=8,exact_gain=exact,mc_gain=emp.mean(),mcse=emp.std(ddof=1)/np.sqrt(8),abs_error=abs(exact-emp.mean()),max_rep_error=np.max(np.abs(emp-exact)),ess_median=np.median(ee),ess_lt10_fraction=(ee<10).mean()))
                    xmean=param['xm'].mean(1)
                    pvals={'energy':(diag['energy_4096_0']+diag['energy_4096_1'])/2}
                    for j,k in enumerate(('Na','Cl','HCO3')):
                        pvals[k+'_bias']=(xmean[:,j]-data['panel'][:,j])*norma[j];pvals[k+'_mae']=abs(pvals[k+'_bias'])
                    for i,r in enumerate(seeds['read'][-1]):r.update({k:v[i] for k,v in pvals.items()})
            for arm in arms:
                metrics=all_metrics+(['energy','Na_bias','Cl_bias','HCO3_bias','Na_mae','Cl_mae','HCO3_mae'] if task=='B' and arm=='read' else [])
                rows=trial_mean(seeds[arm],metrics);cache[label,task,arm]=rows
                for mode in modes:
                    r=selected(rows,mode);tag=dict(cfg,task=task,arm=arm,history=mode)
                    a=aggregate(r,['mae','mean_square','crps','bias'],tag)
                    for suff in ('','_lo','_hi'):a['rmse'+suff]=np.sqrt(a.pop('mean_square'+suff))
                    results['A_B_点预测与分布误差'].append(a)
                    for low in (0,4,8):
                        horizon=[z for z in r if low<z['t']<=low+4]
                        if horizon:results['按时距评分'].append(aggregate(horizon,['mae','crps'],dict(tag,horizon=f'{low}-{low+4}h')))
                    fit=selected(tk,mode);rate=np.average([z['y']>=3 for z in fit],weights=patient_weights(fit))
                    for z in r:z['ref_brier']=(rate-z['event'])**2
                    rk=aggregate(r,['brier','ref_brier','prob','event','calibration_bias'],tag)
                    rk.update(positive_patients=len({z['pid'] for z in r if z['event']}),positive_targets=len({z['target'] for z in r if z['event']}),skill=1-rk['brier']/rk['ref_brier'])
                    rk['auroc'],rk['average_precision']=risk_ranking(r);results['D_高血酮风险'].append(rk)
                    results['E_区间校准'].append(aggregate(r,['wis']+[m+str(l) for l in (50,80,90) for m in ('coverage','width','below','above')],tag))
                    if task=='B' and arm=='read':
                        good=np.array([rr['mode']==mode for rr in keys]);pa=data['panel'][good]*escale
                        tt=np.array([rr['mode']==mode for rr in tk]);xx=td['panel'][tt]*escale
                        tw=patient_weights(fit);tw/=tw.sum()
                        ref=cdist(pa,xx)@tw-.5*(tw@cdist(xx,xx)@tw)
                        for rr,v in zip(r,ref):rr.update(panel_reference=v,energy_gain=v-rr['energy'])
                        results['H_电解质面板'].append(aggregate(r,['energy','panel_reference','energy_gain','Na_bias','Cl_bias','HCO3_bias','Na_mae','Cl_mae','HCO3_mae'],tag))
                m=selected(rows,'mask');k=[dict(z,mode='mask') for z in selected(rows,'keep')]
                results['F_遮挡代价'].append(compare(k,m,['mae','crps','brier','wis'],dict(cfg,task=task,arm=arm,sign='mask minus keep')))
            for mode in modes:
                if task=='A':
                    if traj[mode][0]:
                        mix=traj[mode][0]
                        for j,r in enumerate(mix):
                            for k in ('change_mae','gain','direction'):
                                r[k]=np.mean([v[j][k] for v in traj[mode]])
                        rec=aggregate(mix,['change_mae','persistence_mae','gain'],dict(cfg,history=mode))
                        nz=[r for r in mix if r['non_tie']]
                        if nz:rec['direction_non_tie']=aggregate(nz,['direction'],{})['direction']
                        results['G_双终点变化'].append(rec)
                else:
                    rd=selected(cache[label,task,'read'],mode);bl=selected(cache[label,task,'blind'],mode)
                    results['B_读报告收益'].append(compare(rd,bl,['mae','crps','brier','wis'],dict(cfg,history=mode)))
                    if compressed:
                        comp=selected(trial_mean(compressed,all_metrics),mode)
                        results['I_D4混合分布压缩'].append(compare(rd,comp,['crps','mae','wis','brier'],dict(cfg,history=mode,sign='compressed minus uncompressed')))
                    for field in ('V','gap'):
                        groups=pol[mode,field];r=trial_mean(groups,['V','delta','gain','select'])
                        pids=sorted({z['pid'] for z in r})
                        arr=[]
                        for records in groups:
                            ww=patient_weights(records);pp=np.searchsorted(pids,[z['pid'] for z in records])
                            arr.append(np.stack([np.bincount(pp,weights=ww*np.array([z[k] for z in records])) for k in ('V','delta','gain','select')],axis=1))
                        arr=np.array(arr);ids=np.random.default_rng(20261204).integers(len(pids),size=(4000,len(pids)))
                        def summary(a):
                            v,d,gain,rate=np.moveaxis(a,-1,0)
                            return np.stack((v,d,v-d,rate,gain,gain-rate*d),axis=-1).mean(0)
                        estimate=summary(arr.mean(1));sample=summary(arr[:,ids].mean(2));lo,hi=np.quantile(sample,[.025,.975],axis=0)
                        row=dict(cfg,history=mode,rule=field,patients=len(pids))
                        for j,k in enumerate(('V','actual','V_minus_actual','read_rate','policy_gain','gain_over_random')):row.update({k:estimate[j],k+'_lo':lo[j],k+'_hi':hi[j]})
                        results['C_事前报告价值'].append(row)
    return results,cache,sets

