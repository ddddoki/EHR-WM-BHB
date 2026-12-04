"""Small network matched to the large network's optimizer and augmentation counts."""
from fit import *
seed=int(sys.argv[1]);geom=torch.tensor(GEOM['D4'],device='cuda',dtype=torch.float32)
views=json.loads(Path(f'{seed}-large-views.json').read_text())
p=Path(f'{seed}-compact-P.pt')
if not p.exists():
    m=new('small',seed);log(seed,kind='config',size='compact',parameters=sum(z.numel() for z in m.parameters()))
    train(m,'P',getdata('train','P'),geom,seed,'compact',p.name,views['P'],lrmax=.00045)
    save(m,p);del m
for init in ('pre','scratch'):
    for task in 'AB':
        tag=f'{seed}-compact-D4-{init}-{task}';dest=Path(tag+'.pt');m=new('small',seed)
        if dest.exists():m.load_state_dict(torch.load(dest,weights_only=True))
        else:
            if init=='pre':m.load_state_dict(torch.load(p,weights_only=True))
            train(m,task,getdata('train',task),geom,seed,'compact',tag,views[task],lrmax=.00045)
            save(m,dest)
        predict(m,task,geom,tag);del m

