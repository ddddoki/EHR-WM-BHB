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
            if int(free)>=14000:break
            status(f"card-{card}",state="waiting_for_memory",seed=seed,free_mib=int(free))
            time.sleep(10)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid.strip(),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        with (HERE/f"{seed}.log").open("xb") as log:
            proc=subprocess.Popen([PY,"-u","fit_stages.py",str(seed)],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
            status(f"card-{card}",state="running",gpu=card,seed=seed,pid=proc.pid,initial_free_mib=int(free),start=time.time())
            code=proc.wait()
        if code and "out of memory" in (HERE/f"{seed}.log").read_text(errors="replace").lower():
            with (HERE/f"{seed}-retry.log").open("xb") as log:
                env["BHB_ENERGY_CHUNK"]="16384"
                code=subprocess.run([PY,"-u","fit_stages.py",str(seed)],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code:raise RuntimeError(f"seed {seed} on GPU {card} failed")
    status(f"card-{card}",state="finished",seeds=jobs)

if __name__=="__main__":
    assert subprocess.check_output(["findmnt","-no","SOURCE","-T",str(HERE)],text=True).strip()=="192.168.9.19:/volume1/Share"
    try:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(card_run,5,[1204,7351]),pool.submit(card_run,7,[4921])]
            for result in jobs:result.result()
        filenames=[f"{s}-{sp}-{level}_PRIVATE.npz" for s in (1204,4921,7351) for sp in ("dev","outer") for level in range(6)]
        filenames.extend(f"{s}-done.json" for s in (1204,4921,7351))
        with tarfile.open(HERE/"predictions.part","w:gz") as archive:
            for f in filenames:archive.add(HERE/f,arcname=f)
        (HERE/"predictions.part").replace(HERE/"predictions_PRIVATE.tgz")
        status("job-status",state="finished",files=len(filenames))
    except Exception as error:
        status("job-status",state="failed",message=str(error));raise
