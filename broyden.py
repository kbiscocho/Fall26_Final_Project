"""PA08: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import circle, circle_jacobian, newton

"""PA08: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import circle, circle_jacobian, newton

def good_update(H,s,y,breakdown_tol=1e-14):
    """Inverse of Broyden's good Jacobian update, or None on relative breakdown.

    Do not mutate H, s, or y. The denominator test is specified in problem.md.
    """
    H = np.array(H, dtype=float, copy=True)
    s = np.array(s, dtype=float, copy=True)
    y = np.array(y, dtype=float, copy=True)

    v = H @ y
    scale = np.linalg.norm(s, 2) * np.linalg.norm(v, 2)
    if scale == 0:
        return None

    denominator = s @ v
    if abs(denominator) <= breakdown_tol * scale:
        return None

    return H + np.outer(s - v, s @ H) / denominator

def solve(F,x0,H0,tol=1e-10,max_iter=60,breakdown_tol=1e-14):
    """Return x, residual, status, converged, iterations, nfev, and history.

    Evaluate the initial residual. Each accepted trial costs one additional F.
    Check residual convergence before attempting the next update. H0 is supplied.
    """
    x = np.array(x0, dtype=float, copy=True)
    H = np.array(H0, dtype=float, copy=True)

    fx = np.asarray(F(x), dtype=float)
    nfev = 1
    residual_norm = float(np.linalg.norm(fx, np.inf))
    history = [dict(iteration=0, residual=residual_norm, step=0.)]

    if not np.isfinite(fx).all():
        status = 'nonfinite'
    elif residual_norm <= tol:
        status = 'converged'
    elif max_iter == 0:
        status = 'max_iter'
    else:
        status = 'max_iter'
        for iteration in range(1, max_iter + 1):
            s = -H @ fx
            trial = x + s
            fx_old = fx
            ftrial = np.asarray(F(trial), dtype=float)
            nfev += 1

            x = trial
            fx = ftrial
            trial_norm = float(np.linalg.norm(fx, np.inf))
            history.append(dict(
                iteration=iteration,
                residual=trial_norm,
                step=float(np.linalg.norm(s, np.inf)),
            ))

            if not np.isfinite(fx).all():
                status = 'nonfinite'
                break
            if trial_norm <= tol:
                status = 'converged'
                break
            if iteration == max_iter:
                status = 'max_iter'
                break

            y = fx - fx_old
            H = good_update(H, s, y, breakdown_tol)
            if H is None:
                status = 'breakdown'
                break

    return dict(
        x=x,
        residual=fx,
        status=status,
        converged=status == 'converged',
        iterations=len(history) - 1,
        nfev=nfev,
        history=history,
    )

def experiment():
    """Return {'broyden': result, 'newton': result} on the circle example.

    Use x0=(.5,.5), H0=solve(J(x0),I), tol=1e-10, max_iter=60.
    Add njev=1 to the Broyden result for its initialization. Newton is supplied.
    """
    x0 = np.array([0.5, 0.5])
    H0 = np.linalg.solve(circle_jacobian(x0), np.eye(2))

    broyden_result = solve(circle, x0, H0)
    broyden_result['njev'] = 1
    newton_result = newton(circle, circle_jacobian, x0)

    return {'broyden': broyden_result, 'newton': newton_result}
