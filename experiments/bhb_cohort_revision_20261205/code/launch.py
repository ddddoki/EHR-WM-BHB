"""Run each seed on a checked idle GPU, then archive protected predictions locally."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import tarfile
import time
HERE=Path(__file__).resolve().parent
os.umask(0o077)
def status(name,**fields):
    path=HERE/(name+".json");part=path.with_suffix(".part")
    part.write_text(json.dumps(dict(time=time.time(),**fields)));part.replace(path)
def run(card,seed):
    info=subprocess.check_output(["nvidia-smi","-i",str(card),"--query-gpu=uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip().split(",")
    if int(info[1])<30000 or int(info[2])>20:raise RuntimeError(f"GPU {card} busy")
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=info[0].strip(),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    with (HERE/f"{seed}.log").open("w") as log:
        proc=subprocess.Popen([sys.executable,"-u",str(HERE/"experiment.py"),str(seed)],env=env,stdout=log,stderr=subprocess.STDOUT,cwd=HERE)
        status(f"card-{card}",state="running",pid=proc.pid,seed=seed)
        code=proc.wait()
    if code:raise RuntimeError(f"seed {seed} exited {code}")
    status(f"card-{card}",state="finished",seed=seed)
if __name__=="__main__":
    cards=list(map(int,sys.argv[1:]));assert len(set(cards))==len(cards)==3
    assert "gpu_gradient_probe_passed" in (HERE/"probe.log").read_text()
    status("job-status",state="running",cards=cards)
    try:
        with ThreadPoolExecutor(3) as pool:list(pool.map(run,cards,(1204,4921,7351)))
        with tarfile.open(HERE/"scores.part","w:gz") as tar:
            for seed in (1204,4921,7351):
                for suffix in ("done.json","dev_PRIVATE.npz","outer_PRIVATE.npz"):
                    name=f"{seed}-{suffix}";tar.add(HERE/name,arcname=name)
        (HERE/"scores.part").replace(HERE/"scores_PRIVATE.tgz")
        status("job-status",state="finished")
    except BaseException as failure:
        status("job-status",state="failed",error=str(failure));raise
