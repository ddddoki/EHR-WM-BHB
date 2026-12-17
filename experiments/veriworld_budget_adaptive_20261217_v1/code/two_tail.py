"""One further exploratory policy: learn a skip criterion on OOF patients."""
from train import *
from evaluate_budget import run
def fit():
    raw=Path('support.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
    cfg=json.loads(raw)
    s=cfg['policies'][0].copy()
    x,w,p,n,a=data(True)
    d=td(a['blind']-a['read'])
    neg=(d<0).double()
    # Fit the priority of V vs MI at the training prevalence of harmful reports,
    # minimizing retained negative score changes, with a stability penalty.
    loss=-d.clamp_max(0.)
    b=1-w@neg
    tgrid=td(np.arange(21)/20)
    parts=[];freq=[]
    for W in weights('TRAIN',w,p,n,4000):
        v=mid(grouped(x['V'],W));m=mid(grouped(x['MI'],W))
        freq.append(W@neg)
        parts.append(torch.stack([-gain(grouped(t*v+(1-t)*m,W),loss,W,b) for t in tgrid],1))
    values=torch.cat(parts).cpu().numpy()
    utility=values[1:].mean(0)-.5*values[1:].std(0,ddof=1)
    j=max(range(len(utility)),key=lambda j:(round(utility[j],12),-abs(j-10),j))
    mass=torch.cat(freq)
    nz,f=torch.unique((mass[1:]*1000).round().long(),return_counts=True)
    s.update(type='two_tail',name='two_tail',skip_grid=nz.tolist(),skip_freq=f.tolist(),
             V_share=j/20,negative_mass=float(mass[0]))
    cfg['policies']=[s]
    cfg['chosen']['primary']=s['name']
    file=Path('two_tail.json')
    file.write_text(json.dumps(cfg,indent=2)+'\n')
    write('skip_fit','V_weight saved_harm robust_objective',[[i/20,float(q),float(utility[i])] for i,q in enumerate(values[0])])
    print('Skip rule locked',hashlib.sha256(file.read_bytes()).hexdigest(),s['V_share'],s['negative_mass'],skipfraction(s,td(H)/100))
def test():
    raw=Path('two_tail.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
    cfg=json.loads(raw)
    initial=json.loads(Path('model.json').read_bytes())
    cfg['policies'].extend([s for s in initial['policies'] if s['name'] in (cfg['chosen']['static'],cfg['initial_choice']['primary'])])
    run(cfg,sys.argv[3],prefix='tail_')
if __name__=='__main__':
    gradients()
    if sys.argv[1]=='fit':fit()
    else:test()
