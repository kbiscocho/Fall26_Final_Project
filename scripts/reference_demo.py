"""Runnable on release day before student implementations; comparison only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import minimize
from model import *
from support import newton

t,z=exact_data()
r=newton(lambda q:model(q,t)-z,lambda q:jacobian(q,t),START,max_iter=100)
print('Exact calibration: Newton',r['status'],physical(r['x']))
print('Closed-form calibration:',physical(closed_form(t,z)))
for T in (.2,1.,4.):
 t,z=data(T)
 fit=minimize(lambda q:objective(q,t,z),START,jac=lambda q:gradient(q,t,z),
              method='BFGS',options={'gtol':1e-8,'maxiter':500})
 print('T',T,'reference converged',fit.success,'parameters',physical(fit.x),
       'objective',fit.fun,'gradient infinity norm',np.linalg.norm(fit.jac,np.inf),
       'condition at truth',np.linalg.cond(jacobian(TRUTH,t)))
