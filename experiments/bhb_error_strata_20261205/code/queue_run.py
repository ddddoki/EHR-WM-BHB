"""Submit only to the requested physical GPUs, then bundle private replay outputs."""
import concurrent.futures
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

HERE=Path(__file__).resolve().parent
PY="/localdir/shuwei/runtime/csuvla-node2/envs/priorrg/bin/python"
os.umask(0o077)

def status(name,**data):
    path=HERE/(name+".json")
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data));tmp.replace(path)

def card_run(card,jobs):
    for seed in jobs:
        while True:
            query=subprocess.check_output(["nvidia-smi",f"--id={card}","--query-gpu=index,uuid,memory.free","--format=csv,noheader,nounits"],text=True)
            index,uid,free=next(csv.reader(io.StringIO(query)))
            assert int(index)==card
            if int(free)>=25000:break
            status(f"card-{card}",state="waiting_for_memory",seed=seed,free_mib=int(free))
            time.sleep(10)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid.strip(),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        with (HERE/f"{seed}.log").open("ab") as log:
            proc=subprocess.Popen([PY,"-u","train_candidate.py",str(seed)],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
            status(f"card-{card}",state="running",gpu=card,seed=seed,pid=proc.pid,initial_free_mib=int(free),start=time.time())
            code=proc.wait()
        if code and "out of memory" in (HERE/f"{seed}.log").read_text(errors="replace").lower():
            with (HERE/f"{seed}-retry.log").open("ab") as log:
                env["BHB_VALUE_BATCH"]="2"
                code=subprocess.run([PY,"-u","train_candidate.py",str(seed)],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code:raise RuntimeError(f"seed {seed} on GPU {card} failed")
    status(f"card-{card}",state="finished",seeds=jobs)

if __name__=="__main__":
    assert subprocess.check_output(["findmnt","-no","SOURCE","-T",str(HERE)],text=True).strip()=="192.168.9.19:/volume1/Share"
    try:
        status("job-status",state="running")
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(card_run,1,[1204]),pool.submit(card_run,2,[4921]),pool.submit(card_run,3,[7351])]
            for result in jobs:result.result()
        filenames=[f"{s}-{sp}-{level}_PRIVATE.npz" for s in (1204,4921,7351) for sp in ("dev","outer") for level in (1,2,3,4)]
        filenames.extend(f"{s}-done.json" for s in (1204,4921,7351))
        with tarfile.open(HERE/"predictions.part","w:gz") as archive:
            for f in filenames:archive.add(HERE/f,arcname=f)
        (HERE/"predictions.part").replace(HERE/"predictions_PRIVATE.tgz")
        status("job-status",state="finished",files=len(filenames))
    except Exception as error:
        status("job-status",state="failed",message=str(error));raise
