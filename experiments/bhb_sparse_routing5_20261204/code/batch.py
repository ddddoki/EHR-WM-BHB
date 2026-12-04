"""Finite job graph for six models, three seeds and the training-patient OOF folds."""
from pathlib import Path
import fcntl,json,os,subprocess,sys,tarfile,time,traceback
ROOT=Path(__file__).resolve().parent
SEEDS=(1204,4921,7351)
def jobs():
    order={}
    for seed in SEEDS:
        def add(action,name,f,deps=()):
            tag=f'{action}_{seed}_{name}_{f}';order[tag]=(list(deps),[action,str(seed),name,str(f)]);return tag
        full=add('pre','main',-1)
        fitted=add('fit','main',-1,[full]);cf=[]
        for f in range(3):
            parent=add('pre','main',f);cf.append(add('fit','main',f,[parent]))
        chem=add('pre','s1',-1);axis=add('pre','s4',-1)
        for name in ('s1','s2','s4','s5'):add('fit',name,-1,[axis if name=='s4' else chem])
        add('policy','s3',-1,[axis,fitted,*cf])
    return order
def stat(phase,**k):
    p=ROOT/'status.part';p.write_text(json.dumps(dict(phase=phase,time=time.time(),**k)));p.replace(ROOT/'status.json')
def run():
    os.chdir(ROOT);os.umask(0o077)
    assert subprocess.check_output(['findmnt','-n','-o','SOURCE','-T','.'],text=True).strip()=='192.168.9.19:/volume1/Share'
    tasks=jobs();active={};retry={};failed={}
    while True:
        for gpu,(p,name,file) in list(active.items()):
            if p.poll() is None:continue
            file.close();del active[gpu]
            if p.returncode==0:(ROOT/(name+'.done')).touch()
            else:
                tail=(ROOT/(name+'.log')).read_text(errors='replace')[-1800:]
                if 'out of memory' in tail.lower() and retry.get(name,0)<2:retry[name]=retry.get(name,0)+1
                else:failed[name]=tail[-350:]
        done={n for n in tasks if (ROOT/(n+'.done')).is_file()}
        if len(done)==len(tasks):break
        if failed and not active:raise RuntimeError(str(failed))
        running={v[1] for v in active.values()}
        ready=[n for n,(deps,_) in tasks.items() if set(deps)<=done and n not in running|done and n not in failed]
        stats=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        for line in stats.splitlines():
            gpu,mem,util=map(int,line.split(','))
            if not ready or gpu in active or mem>900 or util>8:continue
            name=ready.pop(0)
            h=open(name+'.log','a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1')
            p=subprocess.Popen([sys.executable,'-u','train.py',*tasks[name][1]],stdout=h,stderr=subprocess.STDOUT,env=env)
            active[gpu]=(p,name,h)
        stat('training' if active else 'waiting_for_idle_gpu',total=len(tasks),done=len(done),workers={k:dict(job=v[1],pid=v[0].pid) for k,v in active.items()},failed=list(failed))
        time.sleep(8)
    files=[*sorted(ROOT.glob('*--1-?_PRIVATE.npz')),*sorted(ROOT.glob('*-policy_PRIVATE.npz')),*sorted(ROOT.glob('pre_*.log')),*sorted(ROOT.glob('fit_*.log')),*sorted(ROOT.glob('policy_*.log'))]
    assert sum(p.suffix=='.npz' for p in files)==30 and sum(p.suffix=='.log' for p in files)==45,len(files)
    with tarfile.open('results.part','w:gz') as z:
        for p in files:z.add(p,arcname=p.name,recursive=False)
    os.replace('results.part','private-results.tgz');stat('ready',total=len(tasks),done=len(tasks))
if __name__=='__main__':
    with open(ROOT/'controller.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run()
        except Exception as e:stat('failed',error=str(e));traceback.print_exc();sys.exit(1)

