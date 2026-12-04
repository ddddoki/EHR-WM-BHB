"""Build cutoff-visible event tensors from the verified patient split."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import sys,gzip,json,pickle
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_panel_replay_20261202'))
from replay import read_inputs,ANALYTES
ROOT=Path('tmp')/HERE.name
OLD=Path('tmp/bhb_replay_20261202/verified_fold')
with gzip.open('tmp/bhb_five/cases_PRIVATE.pgz','rb') as f:train,val,mu,sd=pickle.load(f)
assert list(ANALYTES)==['glucose','bhb','sodium','chloride','bicarbonate_related']
def weights(rows,ssl):
    keys=lambda r:(r['pid'],r['win'],r['target'])
    copies=Counter(map(keys,rows));targets=Counter((p,w) for p,w,t in copies);wins=Counter(p for p,w in targets)
    return np.asarray([len(rows)/(len(wins)*wins[r['pid']]*targets[r['pid'],r['win']]*copies[keys(r)]) for r in rows],np.float32)
def stamp(r,k):return datetime.fromisoformat(r[k])
def num(r,j):return ((np.log(r['value']) if j<2 else r['value'])-mu[j])/sd[j]
allpids=[];audit={}
for role,original in [('train',train),('inner_validation',val)]:
    windows,records=read_inputs(OLD,role)
    bywin={(w['patient_id'],w['cutoff']):w for w in windows}
    assert len(bywin)==len(windows)
    allpids.append(set(k[0] for k in bywin))
    p_rows=[]
    if role=='train':
        for (pid,win),w in bywin.items():
            p_rows.append(dict(pid=pid,win=win,target=win,mode='keep',t=0.,y=0.,ps=None,c=0.))
    tasks={t:[r for r in original if r['task']==t and r['arm']=='blind'] for t in ['A','B']}
    if p_rows:tasks['P']=p_rows
    for task,rows in tasks.items():
        n=len(rows);seqs=[];fval=np.zeros((n,4),np.float32);ftime=fval.copy();fmask=fval.copy()
        for i,r in enumerate(rows):
            w=bywin[r['pid'],r['win']];cut=stamp(w,'cutoff');hist=[]
            for rid in w['history_record_ids']:
                z=records[rid];j=ANALYTES.index(z['analyte']);t=stamp(z,'available_time');s=stamp(z,'sample_time')
                assert s<=t<=cut
                if z['censoring'] or (j<2 and z['value']<=0) or j==1 and r['mode']=='mask':continue
                hist.append(((t-cut).total_seconds()/3600,j+1,num(z,j),(t-s).total_seconds()/3600))
            seqs.append(sorted(hist))
            if task!='P':continue
            future=sorted([records[k] for k in w['target_record_ids']],key=lambda e:(e['sample_time'],e['record_id']))
            for z in future:
                j=ANALYTES.index(z['analyte'])
                if j==1 or z['censoring'] or (j==0 and z['value']<=0):continue
                k=[0,2,3,4].index(j);dt=(stamp(z,'sample_time')-cut).total_seconds()/3600
                if not 0<dt<=12 or fmask[i,k]:continue
                fval[i,k]=num(z,j);ftime[i,k]=dt/12;fmask[i,k]=1
        T=max(1,max(map(len,seqs)));x=np.zeros((n,T,4),np.float32)
        for i,hist in enumerate(seqs):
            if hist:
                a=np.array(hist);a[:,0]/=72;a[:,3]=np.log1p(a[:,3])/4;x[i,:len(hist)]=a
        panel=np.array([r.get('px') or (0.,0.,0.) for r in rows],np.float32)
        panel=(panel-mu[2:])/sd[2:]
        q=np.array([[r['t']/12,(r.get('ps') if r.get('ps') is not None else r['t'])/12,r.get('c',0)/12] for r in rows],np.float32)
        name=f'{role}-{task}'
        np.savez_compressed(ROOT/(name+'.npz'),x=x,q=q,panel=panel.astype('f'),y=np.array([r['y'] for r in rows],'f'),w=weights(rows,task=='P'),fval=fval,ftime=ftime,fmask=fmask)
        with gzip.open(ROOT/(name+'-keys_PRIVATE.gz'),'wb') as f:pickle.dump([{k:r[k] for k in ('pid','win','target','mode')} for r in rows],f)
        audit[name]=dict(patients=len({r['pid'] for r in rows}),windows=len({(r['pid'],r['win']) for r in rows}),targets=len({r['target'] for r in rows}),rows=n,max_events=T,event_appearances=sum(map(len,seqs)),future_chemistry_labels=int(fmask.sum()),rows_no_train_signal=sum(not h and not fmask[i].any() for i,h in enumerate(seqs)) if task=='P' else 0)
assert not allpids[0]&allpids[1]
audit.update(norm_mu=mu.tolist(),norm_sd=sd.tolist())
(ROOT/'cohort.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=1))

