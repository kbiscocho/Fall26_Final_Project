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
    J0 = jacobian(q0, t)
    H0 = np.linalg.solve(J0, np.eye(J0.shape[0]))

    def residual(q):
        return model(q, t) - z

    result = broyden.solve(
        residual,
        q0,
        H0,
        tol=1e-10,
        max_iter=100,
    )
    result["njev"] = 1
    return result

def fit_noisy(t,z,q0):
    """Minimize the supplied sum-of-squares objective; tol=1e-8, max_iter=500.

    Return the PA09 solver dictionary, preserving failure status.
    """
    def fun(q):
        return objective(q, t, z)

    def grad(q):
        return gradient(q, t, z)

    return bfgs.solve(fun, grad, q0, tol=1e-8, max_iter=500)

def diagnostics(q,t,z,truth):
    """Compute residual/objective/gradient, Jacobian singular values/condition,
    relative physical-parameter error, and RMS noiseless prediction error.
    """
    residual = model(q, t) - z
    J = jacobian(q, t)
    singular_values = np.linalg.svd(J, compute_uv=False)

    if singular_values.size == 0 or singular_values[-1] == 0:
        condition = np.inf
    else:
        condition = float(singular_values[0] / singular_values[-1])

    fitted_physical = physical(q)
    truth_physical = physical(truth)
    parameter_error = (
        np.linalg.norm(fitted_physical - truth_physical, 2)
        / np.linalg.norm(truth_physical, 2)
    )
    prediction_error = float(np.sqrt(np.mean(
        (model(q, t) - model(truth, t)) ** 2
    )))

    return {
        "residual_norm": float(np.linalg.norm(residual, 2)),
        "objective": objective(q, t, z),
        "gradient_norm": float(np.linalg.norm(gradient(q, t, z), np.inf)),
        "singular_values": singular_values,
        "condition": float(condition),
        "parameter_error": float(parameter_error),
        "prediction_error": prediction_error,
    }

def gradient_check(q,t,z,direction,steps):
    """Normalize direction; return absolute centered-difference errors for steps."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d, 2)
    analytic = float(gradient(q, t, z) @ d)

    errors = []
    for step in steps:
        h = float(step)
        numerical = (
            objective(q + h * d, t, z)
            - objective(q - h * d, t, z)
        ) / (2.0 * h)
        errors.append(float(abs(numerical - analytic)))
    return np.asarray(errors, dtype=float)

def run_case(T,seed,sigma=.001,q0=None):
    """Fit the supplied 40-point data, then return diagnostics and solver metadata.

    Default q0=START. Required additional keys: T,seed,sigma,status,converged,
    iterations,nfev,ngev,q. Preserve failures in the experimental record.
    """
    if q0 is None:
        q0 = START

    t, z = data(T=T, seed=seed, sigma=sigma)
    fit = fit_noisy(t, z, q0)
    q = fit["x"]
    result = diagnostics(q, t, z, TRUTH)
    result.update({
        "T": float(T),
        "seed": int(seed),
        "sigma": float(sigma),
        "status": fit["status"],
        "converged": bool(fit["converged"]),
        "iterations": int(fit["iterations"]),
        "nfev": int(fit["nfev"]),
        "ngev": int(fit["ngev"]),
        "q": q,
    })
    return result
