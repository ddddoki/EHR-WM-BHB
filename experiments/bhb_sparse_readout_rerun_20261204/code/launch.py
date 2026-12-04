"""Launch one process per vacant accelerator and emit a private results bundle after all succeed."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

HERE = Path(__file__).resolve().parent
SEEDS = [1204,4921,7351]

def stage(phase, **data):
    tmp=HERE/'stage.part'
    tmp.write_text(json.dumps(dict(phase=phase,unix=time.time(),**data),indent=2))
    tmp.replace(HERE/'stage.json')

def main():
    os.umask(0o077)
    os.chdir(HERE)
    assert subprocess.check_output(['findmnt','-no','SOURCE','-T','.'],text=True).strip()=='192.168.9.19:/volume1/Share'
    fields='index,uuid,name,memory.free,utilization.gpu'
    out=subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True)
    used=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).split())
    cards = [list(map(str.strip,row)) for row in csv.reader(io.StringIO(out))]
    free = [row for row in cards if row[1] not in used and int(row[3])>=40000 and int(row[4])<=5]
    if len(free)<3: raise RuntimeError('Fewer than three vacant GPUs at launch')
    preferred = [1,5,6]
    free.sort(key=lambda row:(int(row[0]) not in preferred,int(row[0])))
    assigned = [dict(seed=s,index=int(c[0]),uuid=c[1],model=c[2],free_mib=int(c[3])) for s,c in zip(SEEDS,free)]
    def worker(row):
        cmd=[sys.executable,'-u','run_seed.py',str(row['seed'])]
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=row['uuid'], ASSIGNED_INDEX=str(row['index']), OMP_NUM_THREADS='1')
        with open(f"{row['seed']}.log",'ab') as log:
            subprocess.run(cmd,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(worker,r) for r in assigned]
        stage('started',assigned=assigned)
        for task in tasks:task.result()
    with tarfile.open('seed-results.tgz.part','w:gz') as tar:
        for seed in SEEDS:
            for suffix in ['complete.json','A-updated_PRIVATE.npz','B-updated_PRIVATE.npz','B-reference_PRIVATE.npz']:
                filename=f'{seed}-{suffix}'
                tar.add(filename,arcname=filename,recursive=False)
    Path('seed-results.tgz.part').replace('seed-results.tgz')
    stage('ready',assigned=assigned)

if __name__=='__main__':
    try:main()
    except Exception as error:
        stage('failed',reason=str(error))
        traceback.print_exc()
        sys.exit(1)
