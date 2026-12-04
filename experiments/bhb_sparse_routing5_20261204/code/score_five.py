"""Patient-level five-bench scoring with matched endpoints and originally trained external baselines."""
import csv,gzip,hashlib,json,math,shutil,sys,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent;BASE=Path('tmp');RUN=BASE/HERE.name;OUT=Path('现在的研究工作/实验结果')/HERE.name
sys.path.insert(0,str(HERE.parent/'bhb_large_pretrain_20261204'))
import score_round as sc
from external_joint import frozen,build,gp_joint
sys.path.insert(0,str(HERE.parent/'bhb_five_supp_20261204'))
import supp_score
SEEDS=sc.SEEDS
def readcsv(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rr):
    assert rr
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rr for k in row)));w.writeheader();w.writerows(rr)
def npz(f):
    with np.load(f) as v:return {k:v[k].astype('d') for k in v.files}
def dist(vals,arm,y):
    w,m,s=[vals[arm+'_'+k] for k in ('w','m','s')];w=w/w.sum(1,keepdims=True)
    return sc.score_dist((w,m,s),y)
def joint_arrays(pi,x,L,y,b,s):
    # Allow a shared or component-specific Cholesky factor and beta.
    L=np.broadcast_to(L,x.shape+(3,));b=np.broadcast_to(b,x.shape);s=np.broadcast_to(s,pi.shape)
    means=np.concatenate((x,y[...,None]),-1);cov=np.zeros(means.shape+(4,))
    cov[:,:,:3,:3]=L@L.swapaxes(-1,-2);cross=(L@b[...,None])[...,0]
    cov[:,:,3,:3]=cross;cov[:,:,:3,3]=cross;cov[:,:,3,3]=s*s+(b*b).sum(-1)
    return pi/pi.sum(1,keepdims=True),means,cov
def score_joint(law,y,panel,scale):
    weights,means,covs=law
    out={'energy4':[],'panel_energy3':[]}
    y4=np.column_stack((panel,np.log(y)))
    for k,size,scales in [('energy4',4,np.array([1,1,1,1/scale[1]])),('panel_energy3',3,scale[2:]/frozen.SCALE)]:
        for w,m,c,target in zip(weights,means,covs,y4):
            m=m[:,:size]*scales;c=c[:,:size,:size]*scales[None,:,None]*scales[None,None,:]
            delta=target[:size]*scales
            one=sum(v*frozen.enorm(x-delta,z) for v,x,z in zip(w,m,c))
            two=sum(w[i]*w[j]*frozen.enorm(m[i]-m[j],c[i]+c[j])*(1 if i==j else 2) for i in range(len(w)) for j in range(i+1))
            out[k].append(one-.5*two)
    return {k:np.array(v) for k,v in out.items()}
def casekey(r):return r['pid'],r['win'],r['target'],r['mode']
def coupled(a,e):
    out=e.copy()
    for k in ('crps','mae'):
        out['blind_'+k]=a[k];out['gain_'+k]=a[k]-e[k]
    return out
def externals(task,keys):
    with gzip.open(BASE/'bhb_five/cases_PRIVATE.pgz','rb') as f:original=[r for r in sc.pickle.load(f)[1] if r['task']==task]
    out={}
    for m in sc.v2.BASELINES:
        raw=json.loads((BASE/'bhb_five'/f'{m}-{task}-pred_PRIVATE.json').read_bytes())
        extra,_=(sc.v2.frozen_predictions(m,task,original,raw) if m in sc.v2.PROB_MODELS else supp_score.empirical_rows(m,task,original))
        extra={sc.v2.key(r):r for r in extra}
        for r in raw:r.update({k:v for k,v in extra[sc.v2.key(r)].items() if k in ('median','brier','wis','prob','event','coverage90','width90')})
        idx={(casekey(r),r['arm']):r for r in raw}
        def series(arm):
            return {k:np.array([idx[casekey(r),arm][k] for r in keys]) for k in ('crps','mae','median','brier','wis','prob','event','coverage90','width90')}
        a=series('blind');out[m]=a if task=='A' else coupled(a,series('read'))
    return out
def summarize():
    OUT.mkdir(parents=True,exist_ok=True)
    info=json.loads((sc.ROOT/'cohort.json').read_text());sd=np.array(info['norm_sd']);mu=np.array(info['norm_mu'])
    specs={}
    with (BASE/'bhb_replay_20261202/verified_fold/inner_validation/records_PRIVATE.jsonl').open(encoding='utf8') as f:
        for r in map(json.loads,f):
            if r['analyte']=='bhb':specs[r['record_id']]=r['specimen_id']
    tables=defaultdict(list);series_by={};grefs={}
    for task in ('A','B'):
        keys,data=sc.cat('inner_validation',task);y=data['y']
        x=data['x'];counts=[len(set(e[e[:,1]>0,0])) for e in x]
        for r,n in zip(keys,counts):r['reports']=n
        models={m:[z] for m,z in externals(task,keys).items()}
        compact='compact-D4-pre';models[compact]=[]
        for seed in SEEDS:
            z=sc.load_np(sc.ROOT/f'{seed}-{compact}-{task}-inner_validation-pred_PRIVATE.npz')
            a,e=[sc.score_dist(d,y) for d in sc.condition(z,data['panel'])]
            vv=a if task=='A' else coupled(a,e)
            if task=='B':
                w=np.ones_like(z['ym'])/z['ym'].shape[1]
                vv.update(score_joint(joint_arrays(w,z['xm'],z['L'],z['ym'],z['beta'],z['s']),y,data['panel'],sd))
            models[compact].append(vv)
        for m in (('main','s1','s5') if task=='A' else ('main','s2','s4','s5')):
            runs=[]
            for seed in SEEDS:
                v=npz(RUN/f'{seed}-{m}--1-{task}_PRIVATE.npz')
                a=dist(v,'blind',y)
                values=a if task=='A' else coupled(a,dist(v,'read',y))
                if task=='B' and 'pi' in v:
                    law=joint_arrays(v['pi'],v['xm'],v['L'][:,None],v['m'],v['beta'][:,None],v['sd'][:,None])
                    values.update(score_joint(law,y,data['panel'],sd))
                    if m=='main':
                        num_a,num_b=independent_checks(law,data['panel'],y,values,v)
                        tables['数值验收'].append(dict(seed=seed,posterior_max_error=num_a,mc_crps_abs_error=num_b))
                        grefs[seed]=values['gain_crps']
                        rr=sc.selected(sc.attach(keys,{'effective_prior':1/(law[0]**2).sum(1),'effective_read':1/(v['read_w']**2).sum(1),'branch_span_log':v['m'].max(1)-v['m'].min(1),**{'prior_'+str(i):law[0][:,i] for i in range(4)},**{'post_'+str(i):v['read_w'][:,i] for i in range(4)}}),'natural')
                        tables['分支权重'].append(sc.aggregate(rr,['effective_prior','effective_read','branch_span_log',*['prior_'+str(i) for i in range(4)],*['post_'+str(i) for i in range(4)]],dict(seed=seed)))
                runs.append(values)
            models[m]=runs
        if task=='B':
            cache=RUN/'jointbase_PRIVATE.gz'
            if cache.exists():joint=sc.read(cache)
            else:
                with gzip.open(BASE/'bhb_five/cases_PRIVATE.pgz','rb') as f:rows=[r for r in sc.pickle.load(f)[1] if r['task']=='B' and r['arm']=='blind']
                joint={m:{casekey(r):v for r,v in zip(rows,vs)} for m,vs in build(rows).items()}
            j=np.array([2,3,4,1]);scale=sd[j].copy();scale[3]=1;loc=mu[j].copy();loc[3]=0
            for m,mp in joint.items():
                xx,cc=map(np.asarray,zip(*(mp[casekey(r)] for r in keys)))
                law=(np.ones((len(keys),1)),((xx-loc)/scale)[:,None],(cc/scale[:,None]/scale[None,:])[:,None])
                models[m][0].update(score_joint(law,y,data['panel'],sd))
            tk,td=sc.cat('train','B');nat=np.array([v['mode']=='natural' for v in tk]);tw=sc.patient_weights(sc.selected(tk,'natural'));tw/=tw.sum()
            a=np.column_stack((td['panel'][nat],np.log(td['y'][nat])/sd[1]));b=np.column_stack((data['panel'],np.log(y)/sd[1]));ref=cdist(b,a)@tw-.5*(tw@cdist(a,a)@tw)
            vals=sc.attach(keys,dict(energy4=ref));tables['Bench5_联合轨迹'].append(sc.aggregate(sc.selected(vals,'natural'),['energy4'],dict(model='empirical-training')))
        for m,runs in models.items():
            metrics=list(runs[0]);seedrows=[]
            trajectories=[]
            for i,run in enumerate(runs):
                rr=sc.attach(keys,run);seedrows.append(rr)
                prim=sc.selected(rr,'natural' if task=='B' else 'all_mask')
                if len(runs)==3:
                    fields=['mae','crps'] if task=='A' else [k for k in ('gain_crps','crps','brier','wis','energy4') if k in run]
                    tables['训练种子评分'].append(sc.aggregate(prim,fields,dict(task=task,model=m,seed=SEEDS[i])))
                if task=='A':trajectories.append(sc.v2.trajectory(prim,specs))
            avg=sc.trial_mean(seedrows,metrics);series_by[task,m]=avg
            if task=='A':
                for mode in ('all_mask','natural','mask','keep'):
                    zz=sc.selected(avg,mode)
                    for grp in ('all','1','2','3+'):
                        sub=[r for r in zz if grp=='all' or (grp=='3+' and r['reports']>=3) or str(r['reports'])==grp]
                        if sub:tables['Bench1_稀疏读前'].append(sc.aggregate(sub,['crps','mae'],dict(model=m,history=mode,reports=grp)))
                keep={casekey(r)[:3]:r for r in sc.selected(avg,'keep')}
                pairs=[dict(r,gap=r['mae']-keep[casekey(r)[:3]]['mae']) for r in sc.selected(avg,'mask')]
                if pairs:tables['同人遮挡'].append(sc.aggregate(pairs,['gap'],dict(model=m)))
                base=trajectories[0]
                for k in ('change_mae','gain'):
                    av=np.mean([[r[k] for r in seq] for seq in trajectories],0)
                    for r,v in zip(base,av):r[k]=v
                if base:tables['双终点变化'].append(sc.aggregate(base,['change_mae','persistence_mae','gain'],dict(model=m)))
            else:
                for mode in ('natural','mask','keep'):
                    sub=sc.selected(avg,mode)
                    tables['Bench2_读报告收益'].append(sc.aggregate(sub,['gain_crps','blind_crps','crps','gain_mae','mae'],dict(model=m,history=mode)))
                    row=sc.aggregate(sub,['brier','coverage90','width90','wis'],dict(model=m,history=mode))
                    row['high_targets']=len({r['target'] for r in sub if r['event']})
                    tables['Bench4_风险与校准'].append(row)
                    if 'energy4' in metrics:tables['Bench5_联合轨迹'].append(sc.aggregate(sub,['energy4','panel_energy3'],dict(model=m,history=mode)))
    for task,special in [('A','s1'),('B','s2'),('B','s4'),('B','s5'),('A','compact-D4-pre'),('B','compact-D4-pre'),('B','NCDSSM-NL')]:
        mode='all_mask' if task=='A' else 'natural'
        a,b=(sc.selected(series_by[task,m],mode) for m in ('main',special))
        fields=[k for k in ('crps','mae','brier','wis','energy4') if k in a[0] and k in b[0]]
        tables['患者配对差'].append(sc.compare(a,b,fields,dict(task=task,reference=special,sign='reference minus main')))
    policy_scores(tables,grefs)
    return tables
def independent_checks(law,x,y,values,v):
    w,m,c=law
    like=[];post=[]
    for i in range(len(x)):
        cov=c[i,:,:3,:3];diff=x[i]-m[i,:,:3];z=np.linalg.solve(cov,diff[...,None])[...,0]
        ll=np.log(w[i])-.5*((diff*z).sum(1)+np.linalg.slogdet(cov)[1]);p=np.exp(ll-ll.max());p/=p.sum();like.append(p)
        post.append(m[i,:,3]+(c[i,:,3,:3]*z).sum(1))
    err=max(np.max(abs(np.stack(like)-v['read_w'])),np.max(abs(np.stack(post)-v['read_m'])))
    assert err<1e-4
    lev=1048576;u=(np.arange(lev)+.5)/lev;rng=np.random.default_rng(606)
    k=rng.choice(w.shape[1],size=lev,p=like[0]);draw=np.sort(np.exp(v['read_m'][0,k]+v['read_s'][0,k]*rng.normal(size=lev)))
    mc=abs(np.mean(abs(draw-y[0])-draw*(2*u-1))-values['crps'][0]);assert mc<.035
    return err,mc
def policy_scores(tables,gains):
    tk,_=sc.cat('train','B');vk,_=sc.cat('inner_validation','B')
    mt=np.array([r['mode']=='natural' for r in tk]);mv=np.array([r['mode']=='natural' for r in vk])
    tr=sc.selected(tk,'natural');va=sc.selected(vk,'natural');w=sc.patient_weights(tr);w/=w.sum()
    with gzip.open(BASE/'bhb_five/cases_PRIVATE.pgz','rb') as f:dataset=sc.pickle.load(f)
    gp=gp_joint(frozen.torch.load(frozen.BASE/'MTGP-B.pt',map_location='cpu',weights_only=True))
    def mtgp(split,records):
        index={casekey(r):r for r in dataset[split] if r['arm']=='blind' and r['task']=='B'}
        vals=[]
        for row in records:
            mean,cov=gp(index[casekey(row)])
            variance=cov[3,3];cond=variance-cov[3,:3]@np.linalg.solve(cov[:3,:3],cov[:3,3])
            vals.append(2*np.exp(mean[3]+.5*variance)*(ndtr(-np.sqrt(cond/2))-ndtr(-np.sqrt(variance/2))))
        return np.array(vals)
    gp_train,gp_val=mtgp(0,tr),mtgp(1,va)
    methods=('main','s3','internal','MTGP','all','none');seedrows=defaultdict(list)
    for seed in SEEDS:
        q=npz(RUN/f'{seed}-policy_PRIVATE.npz')
        for model in methods:
            if model in ('none','all'):
                pred=np.zeros(len(va));sel=np.full(len(va),float(model=='all'))
            else:
                a,b=(gp_train,gp_val) if model=='MTGP' else (q['train_'+model][mt],q['val_'+model][mv])
                idx=np.argsort(a,kind='stable')
                th=a[idx[min(np.searchsorted(w[idx].cumsum(),.5),len(idx)-1)]];pred=b;sel=(b>th).astype(float)
            dv=gains[seed][mv]
            rr=sc.attach(va,dict(rate=sel,actual=dv,selected_gain=sel*dv,pred=pred))
            seedrows[model].append(rr)
    def point(a):return a[...,1]-a[...,0]*a[...,2]
    for m,runs in seedrows.items():
        persons=sorted({r['pid'] for r in va});ar=[]
        for rows in runs:
            weight=sc.patient_weights(rows);idx=np.searchsorted(persons,[z['pid'] for z in rows])
            ar.append(np.column_stack([np.bincount(idx,weights=weight*np.array([r[k] for r in rows])) for k in ('rate','selected_gain','actual','pred')]))
        ar=np.array(ar);i=np.random.default_rng(20261204).integers(len(persons),size=(4000,len(persons)))
        pop=ar.mean(1);boot=ar[:,i].mean(2)
        lo,hi=np.quantile(point(boot).mean(0),[.025,.975])
        tables['Bench3_事前选报告'].append(dict(model=m,patients=len(persons),targets=len({v['target'] for v in va}),read_rate=pop[:,0].mean(),gain_over_random=point(pop).mean(),gain_lo=lo,gain_hi=hi,actual=pop[:,2].mean(),policy_gain=pop[:,1].mean(),estimate=pop[:,3].mean() if m not in ('all','none') else ''))
def finish():
    tables=summarize()
    logs=[]
    for p in sorted(RUN.glob('*.log')):
        if p.name.startswith(('pre_','fit_','policy_')):
            for line in p.read_text(encoding='utf8').splitlines():
                if line.startswith('{'):logs.append(dict(job_id=p.stem,**json.loads(line)))
    assert len({r['job_id'] for r in logs if r['kind']=='start'})==45
    tables['训练与显存']=logs
    for name,rows in tables.items():save(name,rows)
    def row(table,**match):
        return next(r for r in tables[table] if all(r.get(k)==v for k,v in match.items()))
    configs=[('Bench1_稀疏读前','s1','crps',dict(history='all_mask',reports='all')),
        ('Bench2_读报告收益','s2','gain_crps',dict(history='natural')),('Bench3_事前选报告','s3','gain_over_random',{}),
        ('Bench4_风险与校准','s4','brier',dict(history='natural')),('Bench5_联合轨迹','s5','energy4',dict(history='natural'))]
    summary=[]
    for bench,sp,k,tag in configs:
        for model in ('main',sp):
            r=row(bench,model=model,**tag)
            summary.append(dict(bench=bench,model=model,metric=k,value=r[k],lo=r.get(k+'_lo',r.get('gain_lo')),hi=r.get(k+'_hi',r.get('gain_hi')),patients=r['patients']))
    assert all(np.isfinite(z['value']) for z in summary)
    save('五项评测主表',summary)
    lines=['# 稀疏 EHR 患者状态加权 D4 与五个专用模型','','固定第 0 折内层开发验证。表中为三个训练种子各自评分的平均，患者等权，区间采用 4,000 次患者整群重抽。A 主队列 69 人。自然缺测 B 主队列 25 人、38 窗、28 个独立血酮终点。','',
           '| 评测 | 指标 | 250.51 万参数主模型 [95% 区间] | 专用模型 [95% 区间] |','|---|---|---:|---:|']
    for l,r in zip(summary[::2],summary[1::2]):
        fmt=lambda z:f"{z['value']:.3f} [{z['lo']:.3f}, {z['hi']:.3f}]"
        lines.append(f"| {l['bench']} | {l['metric']} | {fmt(l)} | {fmt(r)} |")
    b=row('Bench2_读报告收益',model='main',history='natural')
    lines+=['',f"主模型的读前 CRPS 为 {b['blind_crps']:.3f}，读后为 {b['crps']:.3f}，读后 MAE 为 {b['mae']:.3f} mmol/L。相同患者上的既有模型、稀疏度分层、风险与区间评分、配对差值见附表。Bench 3 的选择器基于同一预测器的折外收益标签学习。Bench 5 使用训练折尺度标准化的四维联合能量分数，另报三维面板分数。",'',
            'P 在全部 590 名训练患者的 6,090 窗上拟合最终编码器。A 为 267 人、749 窗。B 为 124 人、213 窗。Bench 3 的三份折外模型均从预训练起剔除对应患者。专用模型中相同宽度和相同注意力结构的任务共享预训练初始化，各自独立监督拟合。选择器和 250 万参数主模型的权重分别统计。按本轮要求未做模块消融，比较结果用于开发评估。','',
            f"训练日志单卡活跃显存峰值 {max(r['peak_GiB'] for r in logs if r['kind']=='epoch'):.2f} GiB。"]
    (OUT/'实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.4),layout='constrained')
    group=[r for r in tables['Bench2_读报告收益'] if r['history']=='natural']
    for i,r in enumerate(group):
        v=r['crps'];ax.errorbar(v,i,xerr=[[v-r['crps_lo']],[r['crps_hi']-v]],fmt='o',capsize=2,color='#078579' if r['model']=='main' else '#41617e')
    ax.set(yticks=range(len(group)),yticklabels=[r['model'] for r in group],xlabel='Post-report CRPS (mmol/L), 95% patient bootstrap interval');ax.invert_yaxis();fig.savefig(OUT/'读后CRPS.png',dpi=150);plt.close(fig)
    shutil.copyfile(HERE/'运行说明.md',OUT/'运行说明.md')
    files=sorted([*OUT.glob('*.md'),*OUT.glob('*.png'),*OUT.glob('*.csv')])
    for p in OUT.glob('*.csv'):
        assert not set(readcsv(p)[0])&{'pid','patient_id','subject_id','hadm_id','win','target','specimen_id'}
    man=OUT/'SHA256.json';man.write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2,ensure_ascii=False),encoding='utf8')
    with zipfile.ZipFile(OUT/'五项评测数据.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[man]:z.write(p,p.name)
    with zipfile.ZipFile(OUT/'五项评测数据.zip') as z:assert z.testzip() is None
if __name__=='__main__':finish()


