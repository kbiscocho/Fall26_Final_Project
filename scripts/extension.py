"""One bounded extension; select exactly one option and interpret the output."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import project
from model import START

p=argparse.ArgumentParser(); p.add_argument('kind',choices=['noise','initialization'])
p.add_argument('--output',default='results/extension.json'); a=p.parse_args()
rows=[]
for seed in (589,590,591,592):
 if a.kind=='noise':
  for sigma in (1e-4,1e-3,1e-2): rows.append(project.run_case(1.,seed,sigma))
 else:
  for delta in ([0.,0.,0.],[.1,-.1,.1],[-.1,.1,-.1]):
   row=project.run_case(1.,seed,q0=START+np.array(delta)); row['start_delta']=delta; rows.append(row)
def default(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 raise TypeError(type(x).__name__)
dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text(json.dumps(dict(kind=a.kind,results=rows),default=default,indent=2)+'\n')
print('Wrote',len(rows),'extension cases.')
