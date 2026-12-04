"""Preflight forward/backward and active-memory profiling. No weights from this step are reused."""
from train import *
def main():
    p=dataset('train-P',-1);a=dataset('train-A',-1);b=dataset('train-B',-1)
    for name,expected_count in COUNT.items():
        seedall(812);net=Model(name).cuda();assert sum(v.numel() for v in net.parameters())==expected_count
        bb=take(b,slice(0,9))
        if name=='s3':
            loss=net.head(torch.cat((net.encode(bb)[0][:,0],qf(bb['q'])),1)).square().mean()
        else:loss=sup(net,bb,'A' if name=='s1' else 'B').mean()
        loss.backward();assert all(torch.isfinite(x.grad).all() for x in net.parameters() if x.grad is not None)
        if name=='main':
            net.eval()
            with torch.no_grad():
                z,k,n=net.encode(bb);par=net.joint(z[:,0],k,n,bb['q']);torch.testing.assert_close(par[0].sum(1),torch.ones_like(n))
                vv=expected(par);assert vv.min()>-1e-6
        del net
    net=Model('main').cuda();teacher=copy.deepcopy(net.enc).eval().requires_grad_(False)
    aux=nn.ModuleDict(dict(pred=mlp(net.d,net.d,net.d),rec=nn.Linear(net.d,1),future=mlp(net.d+5,net.d,2))).cuda()
    train_loop(net,'pilot-P',take(p,slice(0,384)),813,1,128,lambda t:preloss(net,teacher,aux,t),teacher,aux)
    emit('passed')
if __name__=='__main__':main()

