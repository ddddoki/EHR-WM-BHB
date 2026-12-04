"""Single-use batch entry point. Complete all seeds, then atomically expose the private scoring inputs."""
from pathlib import Path
import fcntl,json,os,subprocess,sys,tarfile,time,traceback
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'bhb_large_pretrain_20261204'
def write_status(phase,**items):
    p=HERE/'status.part';p.write_text(json.dumps(dict(phase=phase,time=time.time(),**items)));p.replace(HERE/'status.json')
def main():
    os.umask(0o077);os.chdir(HERE)
    assert subprocess.check_output(['findmnt','-n','-o','SOURCE','-T',str(HERE)],text=True).strip()=='192.168.9.19:/volume1/Share'
    for n in ['train-B.npz','inner_validation-B.npz','cohort.json']:
        path=HERE/n
        if not path.exists():path.symlink_to(PREV/n)
    py=Path(sys.executable)
    seeds=(1204,4921,7351);todo=[s for s in seeds if not (HERE/f'done-{s}').exists()]
    active={};failed=[];write_status('queued')
    while todo or active:
        for idx,(p,seed,h) in list(active.items()):
            if p.poll() is None:continue
            h.close();del active[idx]
            if p.returncode:failed.append(seed)
        if todo:
            state=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            for line in state.strip().splitlines():
                idx,used,util=map(int,line.split(','))
                if idx in active or used>768 or util>8:continue
                seed=todo.pop(0);env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(idx),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1')
                h=open(f'job-{seed}.log','w')
                p=subprocess.Popen([str(py),'-u','train_module.py',str(seed)],env=env,stdout=h,stderr=subprocess.STDOUT)
                active[idx]=(p,seed,h)
                if not todo:break
        write_status('training',workers={k:{'seed':v[1],'pid':v[0].pid} for k,v in active.items()},queued=todo,failed=failed)
        if todo or active:time.sleep(8)
    if failed:raise RuntimeError('failed training seeds: '+str(failed))
    files=sorted(HERE.glob('*-pred_PRIVATE.npz'))+sorted(HERE.glob('*-diag_PRIVATE.npz'))+sorted(HERE.glob('job-*.log'))
    assert len(files)==78,len(files)
    with tarfile.open('private-results.part','w:gz') as z:
        for p in files:z.add(p,arcname=p.name,recursive=False)
    os.replace('private-results.part','private-results.tgz')
    write_status('ready',seeds=seeds)
if __name__=='__main__':
    with open(HERE/'batch.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as e:
            write_status('failed',error=str(e));traceback.print_exc();sys.exit(1)

