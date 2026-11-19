"""Final Project Code. Reuse corrected PA08/PA09 kernels with attribution."""
import numpy as np
import broyden
import bfgs
from model import model,jacobian,objective,gradient,data,TRUTH,START,physical

def fit_exact(t,z,q0):
    """Solve the square noiseless residual system; initialize H0 from jacobian.

    Use Broyden tol=1e-10, max_iter=100, and add njev=1 for initialization.
    Return the PA08 solver dictionary. See problem.md for the contract.
    """
    raise NotImplementedError('Connect Broyden to exact calibration')

def fit_noisy(t,z,q0):
    """Minimize the supplied sum-of-squares objective; tol=1e-8, max_iter=500.

    Return the PA09 solver dictionary, preserving failure status.
    """
    raise NotImplementedError('Connect BFGS to noisy fitting')

def diagnostics(q,t,z,truth):
    """Compute residual/objective/gradient, Jacobian singular values/condition,
    relative physical-parameter error, and RMS noiseless prediction error.
    """
    raise NotImplementedError('Compute independent diagnostics')

def gradient_check(q,t,z,direction,steps):
    """Normalize direction; return absolute centered-difference errors for steps."""
    raise NotImplementedError('Verify the supplied analytic gradient')

def run_case(T,seed,sigma=.001,q0=None):
    """Fit the supplied 40-point data, then return diagnostics and solver metadata.

    Default q0=START. Required additional keys: T,seed,sigma,status,converged,
    iterations,nfev,ngev,q. Preserve failures in the experimental record.
    """
    raise NotImplementedError('Assemble a reproducible experiment record')
