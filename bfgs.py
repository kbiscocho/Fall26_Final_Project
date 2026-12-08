"""PA09: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import (strong_wolfe, steepest_descent, quadratic, quadratic_gradient,
                     rosenbrock, rosenbrock_gradient)

def inverse_update(H,s,y,curvature_tol=1e-12):
    """Return inverse BFGS, or a copy of H if the relative curvature test fails.

    Do not mutate inputs. Use the formula and skip criterion in problem.md.
    """
    H = np.array(H, dtype=float, copy=True)
    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=float)

    ys = float(y @ s)
    scale = float(np.linalg.norm(y, 2) * np.linalg.norm(s, 2))
    if scale == 0 or ys <= curvature_tol * scale:
        return H

    rho = 1.0 / ys
    V = np.eye(H.shape[0], dtype=float) - rho * np.outer(s, y)
    return V @ H @ V.T + rho * np.outer(s, s)

def solve(f,g,x0,H0=None,tol=1e-8,max_iter=200,line_search=strong_wolfe,curvature_tol=1e-12):
    """Integrate inverse BFGS with the supplied line search.

    Return x, objective, gradient, status, converged, iterations, nfev, ngev,
    and history. Count all f/g calls, including those inside line_search.
    H0 defaults to I. Check convergence initially and after accepted steps.
    Use the callable passed in line_search; tests also supply a failure stub.
    """
    x = np.array(x0, dtype=float, copy=True)
    H = np.eye(x.size, dtype=float) if H0 is None else np.array(H0, dtype=float, copy=True)

    nfev = 0
    ngev = 0

    def fun(z):
        nonlocal nfev
        nfev += 1
        return f(z)

    def grad(z):
        nonlocal ngev
        ngev += 1
        return g(z)

    fx = float(fun(x))
    gx = np.array(grad(x), dtype=float, copy=True)

    history = [dict(
        iteration=0,
        objective=float(fx),
        gradient_norm=float(np.linalg.norm(gx, np.inf)),
        step=0.,
        curvature=None,
        skipped=False,
    )]

    if not np.isfinite(x).all() or not np.isfinite(fx) or not np.isfinite(gx).all():
        status = 'nonfinite'
    elif np.linalg.norm(gx, np.inf) <= tol:
        status = 'converged'
    else:
        status = 'max_iter'
        for k in range(max_iter):
            p = -H @ gx
            if not np.isfinite(p).all():
                status = 'nonfinite'
                break
            slope = float(gx @ p)
            if not np.isfinite(slope):
                status = 'nonfinite'
                break
            if slope >= 0:
                status = 'not_descent'
                break

            alpha = line_search(fun, grad, x, p, fx, gx)
            if alpha is None or not np.isfinite(alpha) or alpha <= 0:
                status = 'line_search_failed'
                break

            s = alpha * p
            x_old = x
            g_old = gx
            x = x_old + s

            fx = float(fun(x))
            gx = np.array(grad(x), dtype=float, copy=True)
            y = gx - g_old

            ys = float(y @ s)
            scale = float(np.linalg.norm(y, 2) * np.linalg.norm(s, 2))
            skipped = (scale == 0 or ys <= curvature_tol * scale)
            H = inverse_update(H, s, y, curvature_tol)

            history.append(dict(
                iteration=k + 1,
                objective=float(fx),
                gradient_norm=float(np.linalg.norm(gx, np.inf)),
                step=float(np.linalg.norm(s, np.inf)),
                curvature=float(ys),
                skipped=bool(skipped),
            ))

            if not np.isfinite(x).all() or not np.isfinite(fx) or not np.isfinite(gx).all():
                status = 'nonfinite'
                break
            if np.linalg.norm(gx, np.inf) <= tol:
                status = 'converged'
                break

    converged = (status == 'converged')
    iterations = len(history) - 1
    return dict(
        x=x,
        objective=float(fx),
        gradient=gx,
        status=status,
        converged=converged,
        iterations=iterations,
        nfev=nfev,
        ngev=ngev,
        history=history,
    )

def experiment():
    """Return quadratic and rosenbrock dictionaries, each with bfgs and steepest.

    Starts: (2,-1) for quadratic, (-1.2,1) for Rosenbrock.
    Use tol=1e-8 and max_iter=200 for both methods. Steepest descent is supplied.
    Keep failure results: exhausting 200 steps is valid evidence, not a zero.
    """
    quadratic_start = (2, -1)
    rosenbrock_start = (-1.2, 1)

    return {
        'quadratic': {
            'bfgs': solve(quadratic, quadratic_gradient, quadratic_start,
                          tol=1e-8, max_iter=200),
            'steepest': steepest_descent(quadratic, quadratic_gradient,
                                         quadratic_start, tol=1e-8, max_iter=200),
        },
        'rosenbrock': {
            'bfgs': solve(rosenbrock, rosenbrock_gradient, rosenbrock_start,
                          tol=1e-8, max_iter=200),
            'steepest': steepest_descent(rosenbrock, rosenbrock_gradient,
                                         rosenbrock_start, tol=1e-8, max_iter=200),
        },
    }
