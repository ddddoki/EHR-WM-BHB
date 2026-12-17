"""Train residuals for score alignment and revision size, using only pre-read inputs."""
from quarter import *
def reg(X,w,Y,pen):
    mu=w@X;sd=(w@(X-mu).square()).sqrt().clamp_min(1e-9)
    X=(X-mu)/sd
    beta=torch.linalg.solve(X.T@(w[:,None]*X)+pen*torch.eye(X.shape[1],device='cuda'),X.T@(w[:,None]*Y))/sd[:,None]
    return beta,w@Y-mu@beta
def setup():
    x,w,p,n,a=data(True)
    old=torch.load('../veriworld_20261216_r3/train_PRIVATE.pt',map_location='cuda',weights_only=True)
    assert torch.equal(x['V'],old['V']) and torch.allclose(w,old['w'])
    d=td(a['blind']-a['read']);f=ints(a['fold'])
    assert torch.allclose(d,old['blind']-old['read'])
    D=old['D'];v=x['V']
    y=torch.stack((.5*(d+D)-v,D-v,d-v),1)
    assert torch.allclose(v+2*y[:,0]-y[:,1],d)
    params={}
    for name,features in [('spread',['iqr']),('strength',['iqr','V','MI']),
                          ('state',['iqr','V','MI','risk','entropy','med']),
                          ('history',['iqr','V','MI','risk','entropy','med','density','ta'])]:
        X=torch.stack([x[j] for j in features],1)
        pens=[.01,.1,.5,2.,10.,100.,1e6]
        errs=[]
        for pen in pens:
            out=torch.empty_like(y)
            for j in range(10):
                idx=f!=j;wt=w[idx]/w[idx].sum()
                beta,c=reg(X[idx],wt,y[idx],pen)
                out[~idx]=X[~idx]@beta+c
            errs.append(w@(y-out).square())
        chosen=[pens[i] for i in torch.stack(errs).argmin(0).tolist()]
        fits=[reg(X,w,y,k) for k in chosen]
        params[name]=dict(features=features,penalty=chosen,coef=[b[:,i].tolist() for i,(b,c) in enumerate(fits)],
                          bias=[float(c[i]) for i,(b,c) in enumerate(fits)])
    raw=json.dumps(params,indent=2)+'\n'
    Path('alignment_fit.json').write_text(raw)
    print('locked',hashlib.sha256(raw.encode()).hexdigest(),{k:r['penalty'] for k,r in params.items()})
def evaluate():
    raw=Path('alignment_fit.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
    x,w,p,n,a=data(False)
    v=x['V']
    scores=dict(V=v,IQR=x['iqr'])
    for k,g in json.loads(raw).items():
        X=torch.stack([x[j] for j in g['features']],1)
        align,size,total=(X@td(g['coef']).T+td(g['bias'])).T
        scores[k+'_split']=v+2*align-size
        scores[k+'_one']=v+total
    d=td(a['blind']-a['read'])
    cols=defaultdict(list)
    for W in weights('BHB',w,p,n,4000):
        for k,s in scores.items():
            z=grouped(s,W)
            for h in B:cols[k,h].append(gain(z,d,W,h/100))
    z={k:torch.cat(t).cpu().numpy() for k,t in cols.items()};rows=[]
    for k in scores:
        for h in B+['mean20_25_30']:
            val=lambda t:z[t,h] if h in B else sum(z[t,i] for i in (20,25,30))/3
            rows.append([k,h,*interval(val(k)),*interval(val(k)-val('IQR')),*interval(val(k)-val('V'))])
        print(k,np.round([z[k,h][0] for h in B],5))
    save('alignment','rule budget gain lower upper vs_IQR IQR_low IQR_high vs_V V_low V_high',rows)
def compact():
    x,w,p,n,a=data(False)
    src=np.load(C/'input_PRIVATE.npz')
    te=np.load(C/'VW_-1_PRIVATE.npz')
    assert np.array_equal(te['ix'],np.arange(47))
    assert np.allclose(a['times'],src['q'][:47])
    assert np.allclose(a['w'],src['w'][:47]/30)
    assert np.array_equal(a['pid'][:,None]==a['pid'][None],src['pid'][:47,None]==src['pid'][None,:47])
    features={k:td(te[j]) for k,j in [('V','V'),('iqr','SD'),('MI','MI')]}
    cfg=json.loads(Path('locked.json').read_text())
    assert cfg['params']['residual_IQR']['features']==['iqr']
    coef=cfg['params']['residual_IQR']['coef'][0]
    extra={'residual_IQR':features['V']+coef*features['iqr']}
    for k in ('EHR','Health'):
        z=np.load(C/f'{k}_-1_PRIVATE.npz');assert np.array_equal(z['ix'],te['ix'])
        extra[k]=td(z['V'])
    extra.update({k:td(t) for k,t in np.load(C/'legacy/matched_scores_PRIVATE.npz').items()})
    extra['time_to_draw']=td(te['short'])
    d=td(te['blind']-te['read'])
    parts=defaultdict(list)
    for W in weights('BHB',w,p,n,4000):
        for k,z in joined(features,W,extra):
            for h in B:parts[k,h].append(gain(z,d,W,h/100))
    out={k:torch.cat(vv).cpu().numpy() for k,vv in parts.items()}
    assert abs(out['V',25][0]-.08236193359166)<1e-8
    result=[]
    for k,h in out:
        result.append([k,h,*interval(out[k,h]),*interval(out[k,h]-out['IQR',h]),*interval(out[k,h]-out['V',h])])
        if h==25:print(k,round(float(out[k,h][0]),6))
    save('compact','rule budget gain lower upper vs_IQR IQR_low IQR_high vs_V V_low V_high',result)
def diagnostics():
    rows=[]
    for train in (True,False):
        x,w,p,n,a=data(train)
        v=x['V']
        z1=grouped(v,w[None]);z2=grouped(x['iqr'],w[None])
        d=td(a['blind']-a['read'])
        D=torch.load('../veriworld_20261216_r3/train_PRIVATE.pt',map_location='cuda',weights_only=True)['D'] if train else td(a['D'])
        for h in (20,25,30,50):
            b=h/100;A=frac(z1,b)[0];U=frac(z2,b)[0]
            q=w*(U-A)
            shared=float(w@torch.minimum(A,U))/b
            nominal=float(q@v)
            shift=float(q@D)
            reward=float(q@d)
            row=['train_oof' if train else 'BHB',h,shared,nominal,shift,reward-shift,reward]
            rows.append(row)
            if h==25:print(row)
    save('diagnostics','setting budget common_fraction IQR_minus_V_anticipated size_gain directional_residual realized_difference',rows)
if __name__=='__main__':
    gradients()
    if sys.argv[1]=='fit':setup()
    elif sys.argv[1]=='compact':compact();diagnostics()
    elif sys.argv[1]=='eval':evaluate()
