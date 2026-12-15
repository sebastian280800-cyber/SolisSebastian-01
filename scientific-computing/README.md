# Scientific computing: numerical PDE benchmarks

Two small, AI-assisted portfolio demonstrations for independent review and practice. They use analytic benchmark problems, not experimental or patient data. They are not evidence of professional engineering or paid AI-training experience.

## Methods

- Transient one-dimensional heat equation: explicit forward Euler, centered finite differences, zero Dirichlet boundaries, sine initial condition. The diffusion number is restricted to 0 < r <= 0.5.
- One-dimensional Poisson equation: piecewise-linear Galerkin finite elements, two-point Gauss quadrature, sparse linear system, zero Dirichlet boundaries.
- Manufactured analytic solutions and grid-refinement verification.

## Reproduce

```bash
cd scientific-computing
python -m pip install -r requirements.txt
python numerical_lab.py
python -m unittest -v
```

## Verified example

| Intervals | Heat maximum nodal error | Poisson maximum midpoint error |
|---:|---:|---:|
| 20 | 4.6856e-4 | 3.0727e-3 |
| 40 | 1.1674e-4 | 7.7034e-4 |
| 80 | 2.9160e-5 | 1.9272e-4 |
| 160 | 7.2885e-6 | 4.8189e-5 |

Both benchmarks exhibit approximately second-order convergence for the selected error metrics. Three local unit tests passed: boundary/finite values, convergence, and unstable-step rejection. Full precision is in results.json.

## Limitations

These are 1D teaching benchmarks with smooth analytic solutions, not general-purpose FEM or CFD solvers. No Gmsh, FEniCSx, or OpenFOAM experience is implied. Review and reproduce the implementation before presenting it in a technical interview.
