"""Finish missing follow-up jobs and run the verified prior calibration on available cards."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue,sys,os,time,subprocess,tarfile
HERE=Path(__file__).resolve().parent
os.umask(0o077)
def bundle(tag,suffix):
    with tarfile.open(HERE/(tag+".part"),"w:gz") as z:
        for s in (1204,4921,7351):
            for ext in (suffix+".json","dev-"+suffix+"_PRIVATE.npz","outer-"+suffix+"_PRIVATE.npz"):
                f=f"{s}-{ext}";z.add(HERE/f,arcname=f)
    (HERE/(tag+".part")).replace(HERE/(tag+"_checked_PRIVATE.tgz"))
def run(card):
    while True:
        try:script,s=jobs.get_nowait()
        except queue.Empty:return
        while True:
            uid,free,util=subprocess.check_output(["nvidia-smi","-i",str(card),"--query-gpu=uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip().split(",")
            if int(free)>30000 and int(util)<40:break
            time.sleep(5)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid.strip(),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        with (HERE/f"checked-{script}-{s}.log").open("w") as log:
            subprocess.run([sys.executable,"-u",script+".py",str(s)],cwd=HERE,check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
        print("completed",script,s,flush=True)
if __name__=="__main__":
    jobs=queue.Queue()
    timing="--timing" in sys.argv
    for s in (1204,4921,7351):
        if timing or not (HERE/f"{s}-follow.json").exists():jobs.put(("follow",s))
        if not timing:jobs.put(("prior_challenger",s))
    cards=list(map(int,[a for a in sys.argv[1:] if a!="--timing"]))
    with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(run,cards))
    if timing:bundle("timing","follow")
    else:bundle("follow","follow");bundle("prior","localprior")
