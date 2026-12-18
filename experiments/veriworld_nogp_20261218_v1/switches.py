"""Post-hoc analysis of differences in patient-weighted quota allocation.
No fitting, score changes or exports of per-report actions.
"""
from prep import *
import evaluate as E
from gates import B
from selector_ablation import grouped,frac

@torch.no_grad()
def run():
    init()
    src=here/'reliable'
    dest=here/'diagnostic'
    dest.mkdir(exist_ok=True)
    groups=['agreement','margin','signal','precision']
    m=json.loads((src/'locks.json').read_bytes())
    assert ref.digest(src/'locks.json')==json.loads((src/'verified.json').read_bytes())['locks']
    locked=[]
    for j,row in enumerate(m['folds']):
        p=here/'reliable_PRIVATE'/f'{j}.pt'
        assert row['seal']==ref.digest(p)
        locked.append(load(p))
    a=ref.cohort(base)
    with np.load(base/ref.INPUT,allow_pickle=False) as f:target={'y':f['y']}
    sums={}
    for j,state in enumerate(locked):
        n,W=ref.samples(a,j)
        h,r=E.full_replay(load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'),target)
        d=h-r
        def action(s):
            return torch.stack([frac(grouped(v.expand_as(W),W),q) for v,q in zip(s,B)],1)
        for model in groups:
            F=action(state[model])
            for suffix in ['no_sim','fixed','no_mag','no_direction','ungated']:
                control=model+'_'+suffix
                D=F-action(state[control])
                assert ((W[:,None]*D).sum(-1).abs()<1e-10).all()
                def measure(a,v):return (W[:,None]*a)@v
                swapped=(W[:,None]*D.relu()).sum(-1)
                positive=measure(D,d.relu())
                harm=measure(D,(-d).relu())
                diff=measure(D,d)
                torch.testing.assert_close(positive-harm,diff)
                payload=torch.stack([swapped,positive,harm,diff],2).cpu().numpy()
                sums[model,control]=sums.get((model,control),0)+payload*n/132
    with (src/'paired.csv').open() as f:
        paired={(r['model'],r['control'],r['budget']):[float(r[k]) for k in ['difference','low','high']]
                for r in E.csv.DictReader(f) if r['allocation']=='patient'}
    rows=[];errors=[]
    for (name,control),v in sums.items():
        for i,b in enumerate(E.BUDGETS[:4]):
            errors.extend(np.array(E.ci(v[:,i,3]))-paired[name,control,b])
            rows.append([name,control,b,*[a for k in range(4) for a in E.ci(v[:,i,k])]])
    worst=float(np.abs(errors).max())
    assert worst<1e-10
    ref.write_csv(dest/'switches.csv','model control budget swap swap_low swap_high positive positive_low positive_high harm harm_low harm_high net net_low net_high',rows)
    ref.write_json(dest/'verified.json',dict(max_err=worst,checks=len(errors),script=ref.digest(here/'switches.py'),
        lock=ref.digest(src/'locks.json'),hashes={'switches.csv':ref.digest(dest/'switches.csv')}))
    print('verified',len(errors),worst)
if __name__=='__main__':run()
