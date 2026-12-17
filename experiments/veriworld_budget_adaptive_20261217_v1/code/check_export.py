from train import *
from selector import NAMES,coefficients
def verify():
    gradients()
    cfg=json.loads(Path('support.json').read_bytes())
    x,w,p,n,a=data(False)
    X=vec(x,NAMES)
    Z=channels(x,[td(u) for u in cfg['params']])
    b=td(list(range(1,1000)))/1000
    co=td(np.stack([coefficients(i/1000) for i in range(1,1000)]))
    pred=co[:,:1]+co[:,1:]@X.T
    old=score(cfg['policies'][0],Z,ranks(Z,w[None]),b)[0]
    assert torch.isfinite(pred).all()
    err=float((pred-old).abs().max())
    assert err<1e-10
    assert torch.equal(pred.argsort(1),old.argsort(1))
    d=td(a['blind']-a['read'])
    results={int(t['budget']):float(t['gain']) for t in csv.DictReader(open('support_frozen_scores.csv')) if t['primary']=='1'}
    for h in H:
        y=gain(grouped(pred[h*10-1],w[None]),d,w[None],h/100)
        assert abs(float(y)-results[h])<1.e-10
    print('Verified 999 budgets, 4 aggregate gains. Score max abs:',err)
    Path('inference_check.json').write_text(json.dumps(dict(budget_grid_size=999,max_absolute_difference=err,all_rankings_identical=True,budgets_scored=H),indent=2)+'\n')
if __name__=='__main__':verify()
