"""Identical independent fits for serial/parallel timing, with raw evidence."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import platform
import socket
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy
import project

def run(item):
 T,seed=item
 try:
  r=project.run_case(T,seed)
  return {k:(v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else v) for k,v in r.items()}
 except Exception as exc:
  return dict(T=T,seed=seed,status='exception',converged=False,error=f'{type(exc).__name__}: {exc}')

def main():
 p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=1); p.add_argument('--count',type=int,default=180)
 p.add_argument('--repeat',type=int,default=1); p.add_argument('--output',default='results/batch.json')
 a=p.parse_args()
 tasks=[((.2,1.,4.)[i%3],589+i) for i in range(a.count)]
 start=time.perf_counter()
 if a.workers==1: rows=list(map(run,tasks))
 else:
  with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as pool: rows=list(pool.map(run,tasks))
 elapsed=time.perf_counter()-start
 meta=dict(workers=a.workers,count=a.count,repeat=a.repeat,elapsed_seconds=elapsed,
           hostname=socket.gethostname(),platform=platform.platform(),processor=platform.processor(),
           cpu_count=os.cpu_count(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
           slurm_job_id=os.getenv('SLURM_JOB_ID'),threads={k:os.getenv(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
           timing='perf_counter wall time, including process pool startup; imports excluded',
           successes=sum(bool(r['converged']) for r in rows),results=rows)
 dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(meta,indent=2)+'\n')
 print(f'{a.workers} workers, {a.count} fits, {elapsed:.3f} s, {meta["successes"]} converged')

if __name__=='__main__': main()
