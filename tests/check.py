"""Public smoke checks. Failing TODOs are expected in an untouched starter."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import project as student

from model import *
t,z=exact_data(); r=student.fit_exact(t,z,START)
assert r['converged'] and np.allclose(r['x'],TRUTH,atol=1e-7)
t,z=data(); fit=student.fit_noisy(t,z,START)
assert fit['converged']
d=student.diagnostics(fit['x'],t,z,TRUTH)
assert np.isclose(d['objective'],objective(fit['x'],t,z))
errors=student.gradient_check(START,t,z,np.array([1.,-2.,.5]),np.array([1e-2,1e-4]))
assert errors[1]<errors[0]/100

print('Public numerical checks passed.')
