"""Check public manifests, fold aggregation and paired differences without private data."""
import csv,hashlib,json,math
from pathlib import Path
root=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def close(x,y):assert math.isclose(float(x),float(y),abs_tol=2e-11,rel_tol=1e-10),(x,y)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8')))
def run(folder):
    here=root/folder
    m=json.loads((here/'locks.json').read_bytes())
    audit=json.loads((here/'verified.json').read_bytes())
    assert len(m['folds'])==5 and audit['checks']==840 and audit['max_err']<1e-9
    assert audit['max_budget_err']<1e-9 and digest(here/'locks.json')==audit['locks']
    if 'first_lock' in m:assert digest(root/'results/locks.json')==m['first_lock']
    if 'evaluation' in audit:assert digest(root/'evaluate.py')==audit['evaluation']
    for k,v in m['source'].items():assert digest(root/k)==v,k
    for k,v in audit['hashes'].items():assert digest(here/k)==v,k
    fold={(r['allocation'],r['policy'],r['budget'],int(r['fold'])):float(r['gain']) for r in read(here/'folds.csv')}
    gains={(r['allocation'],r['policy'],r['budget']):float(r['gain']) for r in read(here/'gains.csv')}
    assert len(gains)==len(m['policies'])*3*5 and len(fold)==5*len(gains)
    for (q,k,b),val in gains.items():
        if q!='window':close(val,sum(n*fold[q,k,b,j] for j,n in enumerate([27,27,26,26,26]))/132)
        if b=='mean':close(val,sum(gains[q,k,b0] for b0 in ['10','25','50','75'])/4)
    for row in read(here/'paired.csv'):
        q,k,h,b=[row[u] for u in ['allocation','model','control','budget']]
        close(gains[q,k,b]-gains[q,h,b],row['difference'])
        assert int(row['winning_folds'])==sum(fold[q,k,b,j]-fold[q,h,b,j]>1e-12 for j in range(5))
    for row in read(here/'summary.csv'):
        q=row['allocation'];model=row['model']
        s=[x for x in read(here/'simultaneous.csv') if (x['allocation'],x['model'])==(q,model)]
        assert len(s)==4*int(row['controls'])
        assert sum(float(x['difference'])>1e-12 for x in s)==int(row['positive_pairs'])
        assert sum(float(x['lower_joint'])>1e-12 for x in s)==int(row['positive_lower'])
    print(folder,len(gains),'gains, hashes, paired differences and fold wins verified')
    return gains
if __name__=='__main__':
    a,b=run('results'),run('followup')
    for k in a.keys()&b.keys():close(a[k],b[k])
    c=run('reliable')
    for k in a.keys()&c.keys():close(a[k],c[k])
    assert json.loads((root/'reliable/locks.json').read_bytes())['second_lock']==digest(root/'followup/locks.json')
    d=run('guard')
    for k in a.keys()&d.keys():close(a[k],d[k])
    guard=json.loads((root/'guard/locks.json').read_bytes())
    assert guard['second_lock']==digest(root/'reliable/locks.json')
    assert guard['diagnostic']==digest(root/'diagnostic/verified.json')
    for k,sub,script in [('diagnostic','reliable','switches.py'),('guard_diagnostic','guard','guard_switches.py')]:
        v=json.loads((root/k/'verified.json').read_bytes())
        assert v['lock']==digest(root/sub/'locks.json')
        assert v['script']==digest(root/script)
        assert v['hashes']['switches.csv']==digest(root/k/'switches.csv')
        g=c if sub=='reliable' else d
        for row in read(root/k/'switches.csv'):
            i=row['budget']
            close(float(row['positive'])-float(row['harm']),row['net'])
            close(g['patient',row['model'],i]-g['patient',row['control'],i],row['net'])
        print(k,'decompositions verified')
    print('matched cross-round gains',len(a.keys()&b.keys()))
