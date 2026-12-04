"""Interaction, report-value ranking, panel marginals and the direct-regression reference."""
from score_round import *
from collections import Counter
from scipy.special import ndtr
def absnorm(m,s):
    z=m/s
    return s*(2/np.sqrt(2*np.pi)*np.exp(-.5*z*z) + z*(2*ndtr(z)-1))
def high_low(rows,th):
    hi=[z for z in rows if z['V']>th];lo=[z for z in rows if z['V']<=th]
    def patients(rr):
        w=patient_weights(rr);v=defaultdict(float)
        for a,r in zip(w,rr):v[r['pid']]+=a*r['delta']
        return v
    h,l=patients(hi),patients(lo)
    people=sorted(set(h)|set(l));hh=np.array([h.get(p,np.nan) for p in people]);ll=np.array([l.get(p,np.nan) for p in people])
    if not h or not l:return dict(high_patients=len(h),low_patients=len(l),high_minus_low=None)
    rr=np.random.default_rng(20261204).integers(len(people),size=(4000,len(people)))
    ok=np.isfinite(hh[rr]).any(1)&np.isfinite(ll[rr]).any(1)
    q=np.nanmean(hh[rr[ok]],axis=1)-np.nanmean(ll[rr[ok]],axis=1)
    low,high=np.quantile(q,[.025,.975]) if min(len(l),len(h))>1 else (None,None)
    return dict(high_patients=len(h),low_patients=len(l),high_actual=np.mean(list(h.values())),low_actual=np.mean(list(l.values())),high_minus_low=np.mean(list(h.values()))-np.mean(list(l.values())),lo=low,hi=high)
def main():
    results=defaultdict(list);meta=json.loads((ROOT/'cohort.json').read_text());norma=np.array(meta['norm_sd'][2:]);keys,d=cat('inner_validation','B');tk,_=cat('train','B')
    direct=read(Path('tmp/bhb_blueprint_run_20261204/direct_PRIVATE.gz'))
    for size,g,init in CONFIG:
        label=f'{size}-{g}-{init}';cfg=dict(model=label,size=size,geometry=g,initialization=init)
        runs=[];panmetrics=[]
        for seed in SEEDS:
            name=f'{seed}-{label}-B';p=load_np(ROOT/(name+'-inner_validation-pred_PRIVATE.npz'));dg=load_np(ROOT/(name+'-inner_validation-diag_PRIVATE.npz'));dt=load_np(ROOT/(name+'-train-diag_PRIVATE.npz'))
            a,b=condition(p,d['panel']);ax=score_dist(a,d['y']);bx=score_dist(b,d['y'])
            m=p['xm'];dev=m-m.mean(1,keepdims=True)
            covariance=(p['L']@p['L'].transpose(0,1,3,2)+dev[:,:,:,None]*dev[:,:,None,:]).mean(1)
            corr=covariance/np.sqrt(np.diagonal(covariance,axis1=1,axis2=2)[:,:,None]*np.diagonal(covariance,axis1=1,axis2=2)[:,None,:])
            component_sd=np.sqrt((p['L']**2).sum(-1))
            means={};sws=component_sd
            for j,k in enumerate(('Na','Cl','HCO3')):
                mu=m[:,:,j];s=sws[:,:,j]
                means[k+'_crps']=norma[j]*(absnorm(mu-d['panel'][:,j,None],s).mean(1)-.5*absnorm(mu[:,:,None]-mu[:,None,:],np.sqrt(s[:,:,None]**2+s[:,None,:]**2)).mean((1,2)))
            for j,k in [(0,1),(0,2),(1,2)]:means[f'within_corr{j}{k}']=corr[:,j,k]
            panmetrics=list(means)
            for k in ('crps','mae','brier','wis'):means['delta_'+k]=ax[k]-bx[k]
            means.update(read_crps=bx['crps'],V=(dg['V_4096_0']+dg['V_4096_1'])/2,delta=ax['crps']-bx['crps'])
            rows=attach(keys,means);runs.append(rows)
            tr=attach(tk,dict(V=(dt['V_4096_0']+dt['V_4096_1'])/2))
            for mode in ('natural','mask','keep'):
                rr=selected(rows,mode);th=cutoff(selected(tr,mode),'V');results['C_高低预计价值组'].append(dict(cfg,seed=seed,history=mode,threshold=th,**high_low(rr,th)))
                flag=np.array([z['mode']==mode for z in keys]);w=patient_weights(rr);w/=w.sum()
                for budget in (256,4096):
                    sensitivity={}
                    for field in ('V','energy'):
                        rep1,rep2=(dg[f'{field}_{budget}_{j}'][flag] for j in (0,1))
                        sensitivity[field]=np.average((rep1+rep2)/2,weights=w)
                        sensitivity[field+'_rep_abs_diff']=np.average(abs(rep1-rep2),weights=w)
                    results['C_H_积分预算复核'].append(dict(cfg,seed=seed,history=mode,scenarios=budget,**sensitivity))
                cm=m.mean(1)[flag];dx=cm-np.average(cm,axis=0,weights=w)
                pooled=np.average(covariance[flag]+dx[:,:,None]*dx[:,None,:],axis=0,weights=w)
                pooled/=np.sqrt(np.diag(pooled)[:,None]*np.diag(pooled)[None,:])
                observed=np.cov(d['panel'][flag].T,aweights=w)
                observed/=np.sqrt(np.diag(observed)[:,None]*np.diag(observed)[None,:])
                results['H_联合相关结构'].append(dict(cfg,seed=seed,history=mode,**{f'{prefix}{j}{k}':v[j,k] for prefix,v in [('pred_pooled',pooled),('observed_pooled',observed)] for j,k in [(0,1),(0,2),(1,2)]}))
        base=trial_mean(runs,panmetrics+['read_crps']+['delta_'+k for k in ('crps','mae','brier','wis')])
        mask=selected(base,'mask');keep=[dict(z,mode='mask') for z in selected(base,'keep')]
        results['F_隐藏历史后的报告收益变化'].append(compare(keep,mask,['delta_crps','delta_mae','delta_brier','delta_wis'],dict(cfg,sign='masked gain minus retained gain')))
        for mode in ('natural','mask','keep'):
            sub=selected(base,mode);tag=dict(cfg,history=mode)
            results['H_面板边缘与相关'].append(aggregate(sub,panmetrics,tag))
            ref=selected(direct,mode)
            assert Counter((r['pid'],r['target']) for r in ref)==Counter((r['pid'],r['target']) for r in sub)
            def pt(rows,k):
                w=patient_weights(rows);a=defaultdict(float)
                for v,r in zip(w,rows):a[r['pid']]+=v*r[k]
                return a
            q,pd=pt(ref,'direct'),pt(sub,'read_crps')
            pseudo=[dict(pid=p,target='aggregate',gain=q[p]-pd[p]) for p in sorted(q)]
            z=aggregate(pseudo,['gain'],tag);z.pop('distinct_targets');z.pop('paired_windows_targets');z['real_targets']=len({r['target'] for r in sub});results['统计回归同人对照'].append(z)
    for k,rr in results.items():save(k,rr)
if __name__=='__main__':main()

