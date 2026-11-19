"""Fixed core experiment, evidence tables, and plots. Requires project.py."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import project
from model import *
from support import newton

def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [plain(v) for v in x]
 return x

def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--output',default='results/core')
 args=parser.parse_args(); dest=Path(args.output); dest.mkdir(parents=True,exist_ok=True)
 rows=[project.run_case(T,seed) for T in (.2,1.,4.) for seed in (589,590,591,592)]
 (dest/'core.json').write_text(json.dumps(plain(rows),indent=2)+'\n')
 fields=['T','seed','sigma','status','converged','iterations','nfev','ngev','objective',
         'gradient_norm','residual_norm','condition','parameter_error','prediction_error']
 with (dest/'core.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
  writer.writerows({k:r[k] for k in fields} for r in rows)
 t,z=exact_data(); exact=project.fit_exact(t,z,START)
 nr=newton(lambda q:model(q,t)-z,lambda q:jacobian(q,t),START,tol=1e-10,max_iter=100)
 (dest/'exact.json').write_text(json.dumps(plain(dict(broyden=exact,newton=nr,closed_form=closed_form(t,z))),indent=2)+'\n')
 t,z=data(); steps=10.**(-np.arange(1,9)); direction=np.array([1.,-2.,.5])
 errors=project.gradient_check(START,t,z,direction,steps)
 (dest/'gradient-check.json').write_text(json.dumps(dict(steps=steps.tolist(),errors=errors.tolist()),indent=2)+'\n')
 fig,ax=plt.subplots(); ax.loglog(steps,errors,'o-'); ax.set(xlabel='Difference step',ylabel='Absolute directional derivative error'); ax.grid(); fig.tight_layout(); fig.savefig(dest/'gradient-check.png'); plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(9,4))
 for ax,key in zip(axes,('parameter_error','prediction_error')):
  for T in (.2,1.,4.):
   values=[r[key] for r in rows if r['T']==T]
   ax.semilogy([T]*len(values),values,'o')
  ax.set(xlabel='Observation interval endpoint T',ylabel=key.replace('_',' ')); ax.grid()
 fig.tight_layout(); fig.savefig(dest/'conditioning.png'); plt.close(fig)
 print('Wrote',len(rows),'cases to',dest)

if __name__=='__main__': main()
