from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,subprocess,sys,tarfile
HERE=Path(__file__).resolve().parent
FOLLOW="--follow" in sys.argv
TAG="follow" if FOLLOW else "prior"
os.umask(0o077)
def run(pair):
    seed,card=pair
    uuid,free,util=subprocess.check_output(["nvidia-smi","-i",str(card),"--query-gpu=uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip().split(",")
    assert int(free)>20000 and int(util)<20
    with (HERE/f"{TAG}-{seed}.log").open("w") as log:
        subprocess.run([sys.executable,"-u",str(HERE/("follow.py" if FOLLOW else "prior_challenger.py")),str(seed)],check=True,cwd=HERE,
             stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid.strip(),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
if __name__=="__main__":
    with ThreadPoolExecutor(3) as pool:list(pool.map(run,zip((1204,4921,7351),map(int,[a for a in sys.argv[1:] if a!="--follow"]),strict=True)))
    with tarfile.open(HERE/(TAG+".part"),"w:gz") as tf:
        for seed in (1204,4921,7351):
            suffix="follow" if FOLLOW else "localprior"
            for mark in (suffix+".json","dev-"+suffix+"_PRIVATE.npz","outer-"+suffix+"_PRIVATE.npz"):
                name=f"{seed}-{mark}";tf.add(HERE/name,arcname=name)
    (HERE/(TAG+".part")).replace(HERE/(TAG+"_PRIVATE.tgz"))
