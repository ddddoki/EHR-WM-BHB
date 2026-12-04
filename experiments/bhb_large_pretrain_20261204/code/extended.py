"""Additional fixed D4 training-dose comparison, using training data only."""
from fit import *
from evaluate_gpu import task as diagnostic
def run(seed):
    g=torch.tensor(GEOM['D4'],device='cuda',dtype=torch.float32)
    views=json.loads(Path(f'{seed}-large-views.json').read_text())
    stem=f'{seed}-large-D4-pre20'
    p=Path(stem+'-P.pt')
    if not p.exists():
        m=new('large',seed);m.load_state_dict(torch.load(f'{seed}-large-P.pt',weights_only=True))
        # New masks, dropout and shuffles for this continuation; the paired downstream seed is unchanged.
        continuation=seed+30000
        train(m,'P',getdata('train','P'),g,continuation,'large',stem+'-P',80,lrmax=.00023)
        save(m,p);del m
    for task in 'AB':
        tag=stem+'-'+task;dest=Path(tag+'.pt');m=new('large',seed)
        if dest.exists():m.load_state_dict(torch.load(dest,weights_only=True))
        else:
            m.load_state_dict(torch.load(p,weights_only=True))
            train(m,task,getdata('train',task),g,seed,'large',tag,views[task],lrmax=.00045)
            save(m,dest)
        predict(m,task,g,tag);del m
    for role in ('train','inner_validation'):
        torch.cuda.reset_peak_memory_stats();start=time.time();diagnostic(stem+'-B',role)
        print(json.dumps(dict(tag=stem+'-B',role=role,peak_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-start)),flush=True)
    Path(f'extended-done-{seed}').touch()
if __name__=='__main__':
    # Atomic acquisition also permits another newly freed GPU to drain the same queue.
    for seed in SEEDS:
        if Path(f'extended-done-{seed}').exists():continue
        try:Path(f'extended-lock-{seed}').mkdir()
        except FileExistsError:continue
        try:run(seed)
        finally:Path(f'extended-lock-{seed}').rmdir()

