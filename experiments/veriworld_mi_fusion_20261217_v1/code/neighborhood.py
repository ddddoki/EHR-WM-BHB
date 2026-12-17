"""Exploratory sensitivity near the half-budget result, decided after the main comparison."""
from fusion import *
def mean_frac(z,lower,upper):
    h,e=z
    def area(t):
        u=(t-h).clamp_min(0)
        return (u-e).clamp_min(0)+torch.minimum(u,e).square()/(2*e.clamp_min(1e-20))
    return (area(upper)-area(lower))/(upper-lower)
def run(name,config):
    v,m,d,w,p,n=readset(name)
    store=defaultdict(list)
    for W in weights(name,w,p,n,4000):
        for k,z in make(v,m,W,config):
            for h in [40,45,50,55,60,'40-60','0-100']:
                if h in ('40-60','0-100'):
                    b=.5
                    a=mean_frac(z,.4,.6) if h=='40-60' else mean_frac(z,0.,1.)
                    if h=='0-100':assert ((a-mid(z))*W).abs().max()<1.e-10
                else:
                    b=h/100
                    a=frac(z,b)
                assert ((W*a).sum(1)-b).abs().max()<1.e-10
                store[k,h].append((W*(a-b))@d)
    results={q:torch.cat(x).cpu().numpy() for q,x in store.items()}
    for (k,h),x in results.items():
        table.append([name,n,k,h,*interval(x),*interval(x-results['V',h]),*interval(x-results['MI',h])])
    print(name,len(results),'integral check OK')
if __name__=='__main__':
    check()
    table=[]
    run('BHB',json.loads(Path('fit.json').read_text()))
    run('BHB_compact',None)
    save('neighborhood','setting patients rule budget gain lower upper vs_V V_low V_high vs_MI MI_low MI_high',table)
