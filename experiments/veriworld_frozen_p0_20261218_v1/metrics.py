"""Shared paired inference with foldwise reallocation and fixed models."""
import csv
from freeze import *
import evaluate as E
from selector_ablation import grouped,frac
from follow import delete_weights,delete_gain
from evaluate import BUDGETS,ci,simultaneous
OUT=HERE/'results'
def frozen():
    m=json.loads((OUT/'freeze.json').read_bytes())
    assert m['source']==ref.digest(HERE/'freeze.py')
    assert m['upstream']==ref.digest(OLD/'followup/locks.json')
    states=[]
    for j,row in enumerate(m['folds']):
        p=HERE/'frozen_PRIVATE'/f'{j}.pt'
        assert j==row['fold'] and row['seal']==ref.digest(p)
        assert row['reader']==ref.digest(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt')
        assert row['features']==ref.digest(OLD/'packs_PRIVATE'/f'{j}.pt')
        states.append(load(p))
    assert len(states)==5
    return states

def outcomes():
    a=ref.cohort(base)
    with np.load(base/ref.INPUT,allow_pickle=False) as raw:
        return a,{'y':raw['y']}

def report(folds,deletions,out,groups,extra=()):
    data,pt=E.aggregate(folds)
    rows=[];pairs=[];bounds=[];sens=[];foldout=[]
    def vec(k):return data['patient',k][:,:,0]
    def omit(k):
        parts=[]
        point=132*vec(k)[0]
        for (n,s,_),d in zip(folds,deletions):
            g=s['patient',k][0,:,0]
            parts.append((point-n*np.r_[g,g.mean()]+(n-1)*d[k])/131)
        return np.concatenate(parts)
    for (q,k),v in data.items():
        for i,b in enumerate(BUDGETS):
            rows.append([q,k,b,*ci(v[:,i,0]),*ci(v[:,i,1]),v[0,i,2]])
            if q=='patient':
                foldout.append([k,b,*pt[q,k][:,i,0]])
    for group,(model,rivals) in groups.items():
        d=np.stack([vec(model)-vec(k) for k in rivals],1)
        lim,c=simultaneous(d[:,:,:4])
        avg,cc=simultaneous(d[:,:,4])
        for j,k in enumerate(rivals):
            for i,b in enumerate(BUDGETS):
                bounds.append([group,model,k,b,d[0,j,i],lim[j,i] if i<4 else avg[j],c if i<4 else cc])
    allpairs=[(MAIN,k) for (q,k) in data if q=='patient' and k!=MAIN]+list(extra)
    for model,k in dict.fromkeys(allpairs):
        for q in ('patient','window','matched'):
            d=data[q,model][:,:,0]-data[q,k][:,:,0]
            df=pt[q,model][:,:,0]-pt[q,k][:,:,0]
            for i,b in enumerate(BUDGETS):
                pairs.append([q,model,k,b,*ci(d[:,i]),int((df[:,i]>1e-12).sum()),int((df[:,i]<-1e-12).sum())])
        v=omit(model)-omit(k)
        for i,b in enumerate(BUDGETS):
            sens.append([model,k,b,int((v[:,i]>1e-12).sum()),v[:,i].min(),v[:,i].max()])
    ref.write_csv(out/'gains.csv','allocation policy budget gain low high crps crps_low crps_high realized_fraction',rows)
    ref.write_csv(out/'folds.csv','policy budget fold0 fold1 fold2 fold3 fold4',foldout)
    ref.write_csv(out/'paired.csv','allocation model control budget difference low high winning_folds losing_folds',pairs)
    ref.write_csv(out/'simultaneous.csv','family model control budget difference lower_joint critical',bounds)
    ref.write_csv(out/'deletion.csv','model control budget positive_of_132 min_difference max_difference',sens)
    aliases={MAIN:'moments_no_gp','no_sim':'moments_neither','V_only':'V_only','MI_only':'MI_only','mean_only':'support_mean'}
    err=[]
    with (OLD/'followup/gains.csv').open() as f:
        for r in csv.DictReader(f):
            for name,k in aliases.items():
                key=(r['allocation'],name)
                if r['policy']!=k or key not in data:continue
                v=data[key][:,BUDGETS.index(r['budget'])]
                err.extend(np.array(ci(v[:,0])+ci(v[:,1]))-[float(r[s]) for s in 'gain low high crps crps_low crps_high'.split()])
    assert len(err)>=180 and max(map(abs,err))<1e-9
    return dict(checks=len(err),max_difference=float(max(map(abs,err)))),data

def mark(out,files,checks):
    audit=dict(checks,patients=132,draws=135,windows=194,bootstrap=4000,lock=ref.digest(OUT/'freeze.json'),
               source={s:ref.digest(HERE/s) for s in files},
               hashes={f.name:ref.digest(f) for f in out.glob('*.csv')})
    ref.write_json(out/'verified.json',audit)
    print('verified',out.name,checks)

