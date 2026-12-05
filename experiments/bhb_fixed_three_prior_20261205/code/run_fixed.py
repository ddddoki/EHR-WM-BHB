"""Reproduce the locked GPU inference using the specified available GPU."""
import argparse,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--gpu",type=int,required=True)
    card=parser.parse_args().gpu
    uuid,free=subprocess.check_output(["nvidia-smi","-i",str(card),"--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],text=True).strip().split(",")
    if int(free)<6000:raise RuntimeError("Insufficient free memory for fixed inference")
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid.strip(),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    def run(*args):subprocess.run([sys.executable,"-u",*args],cwd=HERE,env=env,check=True)
    for seed in (1204,4921,7351):run("export_member.py",str(seed))
    run("ensemble.py","1204","dev","--probe")
    for split in ("dev","outer"):run("ensemble.py","1204",split)
