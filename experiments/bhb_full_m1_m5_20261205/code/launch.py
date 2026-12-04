import csv,io,os,subprocess,sys,time,json
from pathlib import Path

here=Path(__file__).resolve().parent
os.umask(0o077)
assert subprocess.check_output(["findmnt","-no","SOURCE","-T",str(here)],text=True).strip()=="192.168.9.19:/volume1/Share"
seeds=[1204,4921,7351]
ensemble=len(sys.argv)>1 and sys.argv[1]=="ensemble"
axis=len(sys.argv)>1 and sys.argv[1]=="axis"
suffix="-ensemble" if ensemble else "-axis" if axis else ""
query=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
used=set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).split())
cards=[(int(i),uid.strip()) for i,uid,free,u in csv.reader(io.StringIO(query)) if uid.strip() not in used and int(free)>32000 and int(u)<8]
if not cards:raise RuntimeError("No vacant device")
active=[]
failed=[]
def start(seed,index,uid):
    assert not (here/f"{seed}{suffix}-done.json").exists()
    log=(here/f"{seed}{suffix}.log").open("wb")
    proc=subprocess.Popen([sys.executable,"-u","ensemble.py" if ensemble else "worker.py",str(seed)]+(["axis"] if axis else []),cwd=here,stdout=log,stderr=subprocess.STDOUT,
                          env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
    active.append((seed,index,uid,proc,log))
while seeds or active:
    occupied={r[1] for r in active}
    for index,uid in cards:
        if seeds and index not in occupied:start(seeds.pop(0),index,uid)
    for rec in active.copy():
        seed,index,uid,proc,log=rec
        if proc.poll() is not None:
            log.close();active.remove(rec)
            if proc.returncode:failed.append(seed)
    (here/f"status{suffix}.json").write_text(json.dumps(dict(active=[(r[0],r[1]) for r in active],pending=seeds,failed=failed,time=time.time())))
    if active:time.sleep(3)
if failed:raise SystemExit(1)
