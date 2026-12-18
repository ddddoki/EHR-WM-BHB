"""Check every aggregate using standard Python. No patient files or GPUs needed."""
from pathlib import Path
import collections,csv,json,math
d=Path(__file__).resolve().parent
out=d.parent/'results' if d.name=='code' else d
def csvs(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def doc(name):return json.loads((out/(name+'.json')).read_bytes())
def eq(v,w):
    assert math.isclose(float(v),float(w),abs_tol=1e-10,rel_tol=1.e-10),(v,w)
grids={'main':[10,25,50,75],'all':list(range(10,76,5))}
grids['additional']=[h for h in grids['all'] if h not in grids['main']]
def check(prefix):
    meta=doc(prefix+'locks')
    check=doc(prefix+'checks')
    assert check['multiplicity']==[0,106,38,4] and check['reproduction_error']<1.e-8
    assert check['patients']==132 and check['draws']==135 and check['windows']==194
    assert len(meta['controls'])==12 and len(meta['folds'])==5
    assert all(r.get('v_error',0)<1.e-9 for r in meta['folds'])
    names=meta['methods']+meta['controls']
    def key(r):return (r['mode'],r['policy'],int(r['budget']))
    byfold=collections.defaultdict(list)
    for r in csvs(prefix+'folds'):byfold[key(r)].append(r)
    B={key(r):r for r in csvs(prefix+'budgets')}
    assert len(B)==len(names)*28==check['point_checks']==len(byfold)
    for k,r in B.items():
        m,n,b=k
        batch=byfold[k]
        assert sorted(int(z['fold']) for z in batch)==list(range(5))
        assert sum(int(z['patients']) for z in batch)==132
        eq(sum(float(t['gain'])*int(t['patients'])/132 for t in batch),r['gain'])
        def val(h):return float(B[m,h,b]['gain'])
        eq(val(n)-val('joint'),r['vs_joint'])
        best=max(meta['controls'],key=val)
        eq(val(n)-val(best),r['vs_best'])
        assert best==r['leading_control']
    summaries=csvs(prefix+'summary')
    assert len(summaries)==6*len(names)
    for r in summaries:
        g=grids[r['grid']]
        rows=[B[r['mode'],r['policy'],b] for b in g]
        for k in ['gain','vs_joint']:eq(sum(float(z[k]) for z in rows)/len(g),r[k])
        assert sum(float(z['vs_best'])>1.e-10 for z in rows)==int(r['point_wins'])
        assert int(r['deletion_all_wins'])<=min(int(z['deletion_wins']) for z in rows)
    return B
if __name__=='__main__':
    a=check('');b=check('risk_')
    for k in a.keys()&b.keys():
        for f in ['gain','low','high','vs_best','deletion_wins']:eq(a[k][f],b[k][f])
    T=csvs('risk_accounting')
    assert len(T)==48
    for r in T:
        x=b[r['mode'],r['policy'],int(r['budget'])]
        eq(float(r['positive_change'])+float(r['loss_avoided']),r['net'])
        for i,j in [('net','vs_joint'),('net_low','diff_low'),('net_high','diff_high')]:eq(r[i],x[j])
        assert sum(int(r[k]) for k in ('folds_higher','folds_lower','folds_equal'))==5
    print('Verified',len(a)+len(b),'budget rows and',len(T),'signed decompositions.')
