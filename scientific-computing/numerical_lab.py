"""Synthetic numerical-method demonstrations; no external datasets."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def heat(n=40, diffusivity=0.1, final_time=0.2, cfl=0.4):
    """Forward Euler, centered spatial difference, zero Dirichlet boundaries."""
    if n < 2 or diffusivity <= 0 or final_time <= 0 or not 0 < cfl <= 0.5:
        raise ValueError('Require n >= 2, positive diffusivity/time, 0 < CFL <= 0.5')
    x = np.linspace(0, 1, n + 1)
    h = 1 / n
    steps = int(np.ceil(final_time * diffusivity / (cfl * h*h)))
    dt = final_time / steps
    r = diffusivity * dt / h**2
    u = np.sin(np.pi*x)
    u[[0, -1]] = 0
    for _ in range(steps):
        u[1:-1] += r * (u[:-2] - 2*u[1:-1] + u[2:])
    exact = np.exp(-diffusivity*np.pi**2*final_time)*np.sin(np.pi*x)
    return x, u, float(np.max(np.abs(u-exact)))


def poisson_fem(n=40):
    """Linear Galerkin FEM for -u'' = pi^2 sin(pi*x), u(0)=u(1)=0."""
    if n < 2:
        raise ValueError('Require at least two elements')
    h = 1/n
    x = np.linspace(0, 1, n+1)
    load = np.zeros(n+1)
    # Two-point Gauss quadrature; assemble each element load vector.
    for e in range(n):
        for q in (-1/np.sqrt(3), 1/np.sqrt(3)):
            phi = np.array([(1-q)/2, (1+q)/2])
            xp = x[e] + h*(1+q)/2
            load[e:e+2] += h/2 * np.pi**2*np.sin(np.pi*xp)*phi
    k = diags([-np.ones(n-2), 2*np.ones(n-1), -np.ones(n-2)], [-1,0,1], format='csc') / h
    u = np.r_[0, spsolve(k, load[1:-1]), 0]
    # Midpoint error measures interpolation, not just nodal error.
    mid = (x[1:] + x[:-1])/2
    err = np.max(np.abs((u[1:]+u[:-1])/2-np.sin(np.pi*mid)))
    return x, u, float(err)


def observed_orders(errors):
    return [float(np.log2(a/b)) for a,b in zip(errors[:-1],errors[1:])]


def run():
    grids = [20, 40, 80, 160]
    report = {'grids': grids}
    for name, solver in [('heat_fd', heat), ('poisson_fem', poisson_fem)]:
        errors = [solver(n)[2] for n in grids]
        report[name] = {'errors_linf': errors, 'observed_orders': observed_orders(errors)}
    return report


if __name__ == '__main__':
    report = run()
    Path('results.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
