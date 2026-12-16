# Advanced network neuroscience: virtual lesions and graph dynamics

AI-assisted educational software on invented networks. This is not the original research pipeline, a model of validated tumor biology, or a patient-level predictor.

## Modules

- Weighted hub analysis: degree, strength, nodal efficiency and L2-normalized eigenvector centrality when unique.
- Virtual lesion mapping: isolate nodes and quantify network efficiency and reachability loss with a fixed denominator.
- Network heat diffusion: solve the symmetric graph Laplacian equation by spectral decomposition, with an analytic two-node verification.
- Graph reaction-diffusion: exact heat and logistic substeps via first-order Lie splitting. The state is dimensionless and bounded between zero and one; parameters are illustrative, not estimated.
- Spatially stratified weight null: shuffle positive edge weights within Euclidean length bins, preserving binary support and the within-bin weight multiset. This is not degree-preserving rewiring or an anatomically calibrated null.

## Run

From this directory, with Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python models.py
python visualize.py
```

Outputs include JSON results and PNG/SVG figures. For the notebook, install notebook and execute `python -m notebook walkthrough.ipynb`.

## Interpretation

Graph costs are inverse positive weights, not physical distances. Network metrics are sensitive to weight scaling and graph density. Node isolation is a mathematical perturbation, not a prediction of surgical or functional outcome. Heat diffusion conserves mass on the undirected graph; adding logistic growth changes total mass. The growth simulation is only a toy example of a possible dynamical system. Compare time-step refinements before interpreting split integration. A spatially stratified null controls one aspect of geometry; it cannot establish a causal or clinical effect.

No patient data, published atlas, unpublished study results or original study code are present.
