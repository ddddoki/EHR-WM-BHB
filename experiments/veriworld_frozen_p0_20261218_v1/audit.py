"""Verify exports and point estimates from aggregate files, without CUDA or patient data."""
from pathlib import Path
import csv,hashlib,json,math
base=Path(__file__).resolve().parent
out=base/'results'
def sha(p):return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def read(p):return json.loads(p.read_bytes())
def table(p):return list(csv.DictReader(p.open(encoding='utf8')))
def check(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def verify(folder):
    p=out/folder
    v=read(p/'verified.json')
    assert sha(out/'freeze.json')==v['lock']
    assert (v['patients'],v['draws'],v['windows'],v['bootstrap'])==(132,135,194,4000)
    for f,s in v['source'].items():assert sha(base/f)==s,f
    for f,s in v['hashes'].items():assert sha(p/f)==s,f
    if 'locked' in v:assert v['locked']==sha(p/'locks.json')
    if folder=='half':
        assert v['replicated']
        return
    assert v['checks']==450 and v['max_difference']<1e-9 and v['max_quota_error']<1e-9
    F={(r['policy'],r['budget']):[float(r['fold'+str(i)]) for i in range(5)] for r in table(p/'folds.csv')}
    Y={}
    for r in table(p/'gains.csv'):
        a,k,b=r['allocation'],r['policy'],r['budget']
        y=Y[a,k,b]=float(r['gain'])
        if b=='mean':check(y,sum(Y[a,k,h] for h in ['10','25','50','75'])/4)
        elif a!='matched':check(r['realized_fraction'],float(b)/100)
        if a=='patient':check(y,sum(n*x for n,x in zip([27,27,26,26,26],F[k,b]))/132)
    for r in table(p/'paired.csv'):
        a,k,h,b=[r[z] for z in ('allocation','model','control','budget')]
        check(Y[a,k,b]-Y[a,h,b],r['difference'])
        if a=='patient':
            dif=[x-y for x,y in zip(F[k,b],F[h,b])]
            assert int(r['winning_folds'])==sum(x>1e-12 for x in dif)
            assert int(r['losing_folds'])==sum(x< -1e-12 for x in dif)
    for r in table(p/'simultaneous.csv'):
        k,h,b=[r[z] for z in ('model','control','budget')]
        check(Y['patient',k,b]-Y['patient',h,b],r['difference'])
        assert float(r['lower_joint'])<=float(r['difference'])+1e-10
    print(folder,len(Y),'gain rows and all comparisons verified')
    return Y
def run():
    manifest=read(out/'freeze.json')
    assert manifest['primary']=='VeriWorld' and manifest['reference']=='moments_no_gp'
    assert sha(base/'freeze.py')==manifest['source'] and len(manifest['folds'])==5
    a=verify('ablation');w=verify('world');verify('half')
    for k in a.keys()&w.keys():check(a[k],w[k])
    assert read(out/'world/verified.json')['refits']==180
    models=read(out/'world/locks.json')['models']
    assert len(models)==4 and all(len(r['hashes'])==15 for r in models.values())
    key=lambda n:a['patient',n,'50']
    check(key('VeriWorld'),key('mean_only'))
    y={r['model']:float(r['gain']) for r in table(out/'half/selection.csv')}
    for k in ['VeriWorld','no_sim']:check(y[k],key(k))
    for r in table(out/'half/paired.csv'):check(y[r['model']]-y[r['control']],r['difference'])
    d={r['metric']:float(r['estimate']) for r in table(out/'ablation/half_switches.csv') if r['scope']=='switched_difference'}
    check(d['benefit_contribution']-d['loss_contribution'],d['gain_contribution'])
    check(d['gain_contribution'],key('VeriWorld')-key('no_sim'))
    rd={r['variant']:r for r in table(out/'ablation/reader.csv')}
    for row in rd.values():check(float(row['mean_crps'])-float(rd['full']['mean_crps']),row['full_advantage'])
    print('All checks passed, including half-budget decomposition.')
if __name__=='__main__':run()
