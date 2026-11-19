"""PA08: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import circle, circle_jacobian, newton

def good_update(H,s,y,breakdown_tol=1e-14):
    """Inverse of Broyden's good Jacobian update, or None on relative breakdown.

    Do not mutate H, s, or y. The denominator test is specified in problem.md.
    """
    raise NotImplementedError('Implement the inverse-good update')

def solve(F,x0,H0,tol=1e-10,max_iter=60,breakdown_tol=1e-14):
    """Return x, residual, status, converged, iterations, nfev, and history.

    Evaluate the initial residual. Each accepted trial costs one additional F.
    Check residual convergence before attempting the next update. H0 is supplied.
    """
    raise NotImplementedError('Implement the local Broyden solver')

def experiment():
    """Return {'broyden': result, 'newton': result} on the circle example.

    Use x0=(.5,.5), H0=solve(J(x0),I), tol=1e-10, max_iter=60.
    Add njev=1 to the Broyden result for its initialization. Newton is supplied.
    """
    raise NotImplementedError('Compare the two methods')
