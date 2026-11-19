"""Verify comparable serial/parallel results before interpreting timings."""
import json
from pathlib import Path
import sys
import numpy as np

files=list(map(Path,sys.argv[1:]))
if len(files)<2: raise SystemExit('Usage: compare_batches.py serial.json parallel.json [...]')
baseline=json.loads(files[0].read_text())
for path in files[1:]:
 trial=json.loads(path.read_text()); assert trial['count']==baseline['count']
 for a,b in zip(baseline['results'],trial['results']):
  assert (a['T'],a['seed'],a['status'])==(b['T'],b['seed'],b['status'])
  if 'q' in a: assert np.allclose(a['q'],b['q'],rtol=1e-8,atol=1e-10)
 print(path,'matched all cases; speedup',baseline['elapsed_seconds']/trial['elapsed_seconds'])
