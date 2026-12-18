"""Delete one patient at a time from the evaluation pool. No score refit."""
from lock import *
from replay import ci
from selector_ablation import grouped,frac
import csv
@torch.no_grad()
def run():
    init()
    baseout=here/'membership'
    payload=json.loads((baseout/'locks.json').read_bytes())
    sys.path.insert(0,str(blind))
    from joint import full_replay
    a=cohort()
    with np.load(base/ref.INPUT,allow_pickle=False) as raw:target={'y':raw['y']}
    sums={};mse={}
    keep=['admission_full','admission_no_sim','admission_no_gp','admission_neither','admission_fixed',
          'admission_mean','moments_full','moments_no_gp','prior_full','prior_history_only']
    estimates=['moments_full','moments_no_sim','moments_no_gp','moments_neither','ensemble_mean','direct_sim','inner_constant']
    for j,el in enumerate(payload['folds']):
        path=here/'membership_PRIVATE'/f'{j}.pt'
        assert ref.digest(path)==el['seal']
        state=load(path)
        x=blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'
        assert ref.digest(x)==el['checks'][j][0]
        hidden,read=full_replay(load(x),target)
        ix=np.flatnonzero(a['fold']==j)
        ids=a['pid'][ix]
        n,W=ref.samples(a,j)
        for k in estimates:
            e=(state[k][2]-hidden+read).square()
            mse[k]=mse.get(k,0)+(W@e).cpu().numpy()*(n/132)
        weight=ref.td((np.arange(-1,132)[:,None]!=ids[None])*a['w'][ix][None])
        counts=weight.sum(1)
        Wdel=weight/counts[:,None]
        b=Wdel.new_tensor(D.B)
        for k in keep:
            model=state[k]
            score=model[1]@D.rank_scores(model[0],Wdel) if isinstance(model,tuple) else model[None].expand(len(Wdel),-1,-1)
            A=torch.stack([frac(grouped(row,Wdel),budget) for row,budget in zip(score.unbind(1),D.B)],1)
            assert ((Wdel[:,None]*A).sum(2)-b).abs().max()<1e-9
            v=((Wdel[:,None]*(A-b[None,:,None]))@(hidden-read)).cpu().numpy()
            sums[k]=sums.get(k,0)+v*counts.cpu().numpy()[:,None]
    alln=np.r_[132.,np.full(132,131.)]
    table={(r['policy'],r['budget']):float(r['gain']) for r in csv.DictReader((baseout/'gains.csv').open()) if r['allocation']=='patient'}
    for k in keep:
        v=sums[k]/alln[:,None];sums[k]=np.column_stack([v,v.mean(1)])
        assert max(abs(sums[k][0,i]-table[k,str(b)]) for i,b in enumerate(ref.POINTS))<1e-10
    records=[]
    for k in keep[1:]:
        for i,b in enumerate(ref.POINTS):
            d=(sums['admission_full']-sums[k])[:,i]
            wins=int((d[1:]>1e-10).sum());losses=int((d[1:]< -1e-10).sum())
            records.append([k,b,d[0],d[1:].min(),d[1:].max(),wins,losses,132-wins-losses])
            if b=='mean':print(records[-1])
    ref.write_csv(baseout/'deletions.csv','comparator budget full_minus_other min_after_removal max_after_removal wins losses ties',records)
    pairs=[[l,r,*ci(mse[l]-mse[r])] for l in ('moments_full','ensemble_mean') for r in estimates if r!=l]
    ref.write_csv(baseout/'mse_pairs.csv','left right difference low high',pairs)
    for row in pairs:print(row)
    print('verified',len(records),len(pairs))
if __name__=='__main__':run()
