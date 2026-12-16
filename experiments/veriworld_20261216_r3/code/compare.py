from fit import *
probe()
for key in sys.argv[1:]:
    V,A=t.load(f'sens_{key}_PRIVATE.pt',map_location='cuda',weights_only=True)
    z=load(key);w=z['w'];y=z['blind']-z['read'];d=z['D']
    pid=z['pid'].long();n=int(pid.max())+1
    t.manual_seed(20261216)
    rows={}
    for i in range(0,4001,256):
        sz=min(256,4001-i)
        ix=t.randint(n,(sz,n),device='cuda')
        W=t.zeros_like(ix,dtype=t.double).scatter_add_(1,ix,t.ones_like(ix,dtype=t.double))
        if not i:W[0]=1
        W=W[:,pid]*w
        for name in ['adaptive','bounded']:
            a=A[name];base=W@a
            same=gains(W@y,W@d,base)
            benefit=W@gains(y,d,a)
            for k,v in [('same_mean',same),('personalization',benefit-same),('constant_shift',same-W@gains(y,d,A['fixed']))]:
                rows.setdefault(name+'_'+k,[]).append(100*v/(W@z['blind']))
    summary={}
    for k,v in rows.items():
        a=t.cat(v);summary[k]=[float(a[0]),*t.quantile(a,a.new_tensor([.025,.975])).tolist()]
    print(json.dumps(dict(task=key,metrics=summary),allow_nan=False))
