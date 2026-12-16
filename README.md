# Scientific Computing & Research Portfolio

My research interests include **scientific computing, quantitative modeling, reproducible analysis, neuroimaging, and applied machine learning**.

This repository highlights compact technical projects designed to make analytical methods transparent, reproducible, and easy to audit. The featured portfolio projects use synthetic data, except for the explicitly identified public-data benchmark, and are presented as technical demonstrations rather than clinical validation studies.

## Research background and portfolio chronology

Research activity in 2026 included diffuse glioma biomarker evidence synthesis (April–May and August–September), connectomics-related evidence synthesis (August–September), and longitudinal glioblastoma imaging and structural-network analysis (October). The public software demonstrations were consolidated in December 2026 as separate, AI-assisted educational implementations.

[Research activity timeline](./docs/RESEARCH_TIMELINE.md) · [Software commit history](https://github.com/sebastian280800-cyber/SolisSebastian-01/commits/main/)

## Start here

**Verification:** [77 core unit tests passed on Python 3.10 and 3.12](https://github.com/sebastian280800-cyber/SolisSebastian-01/actions/runs/49728447870); [version-verified public MRI benchmark passed](https://github.com/sebastian280800-cyber/SolisSebastian-01/actions/runs/49728432437). [Scope and project index](./docs/VERIFICATION.md).

For a single local entry point, install `python -m pip install -r requirements.txt` and run `python run_portfolio.py --tests-only` or select an individual project using `--project`. Public data download requires explicit `--public`.

[Quick start and reproduction guide](./docs/QUICKSTART.md) · [Technical interview walkthrough](./docs/INTERVIEW_PREP.md) · [Research-code release checklist](./docs/RESEARCH_RELEASE_CHECKLIST.md) · [Original-code intake](./docs/ORIGINAL_CODE_INTAKE.md)

[Automated software checks and synthetic output artifacts](https://github.com/sebastian280800-cyber/SolisSebastian-01/actions)

## Featured projects

### [Public Neuroimaging Benchmark](./public-benchmark)
Version-checked OpenNeuro ds000114 anatomical MRI quality-control and resampling benchmark, with checksum verification, provenance manifests and separate synthetic tests. Public-image execution is independently verified through its workflow; no clinical or test–retest reliability inference.

**Methods:** NIfTI · CC0 data provenance · git-annex integrity · canonical orientation · resampling QC

[Public MRI benchmark workflow](https://github.com/sebastian280800-cyber/SolisSebastian-01/actions/workflows/public-mri-benchmark.yml)

### [Connectome-Based Predictive Modeling: Survival Analysis](./connectome-prediction)
Synthetic multimodal survival benchmark with ridge Cox regression, nested cross-validation, training-only preprocessing, censor-aware Brier scoring, calibration and paired comparisons of incremental predictive performance. AI-assisted educational implementation, not a clinically validated model.

**Methods:** Cox PH · Breslow baseline hazard · nested validation · IPCW · calibration · network biomarkers

[Interactive notebook](./connectome-prediction/walkthrough.ipynb) · [Implementation](./connectome-prediction/survival.py)

### [Graph Machine Learning: Synthetic Connectomes](./graph-machine-learning)
Two-layer NumPy graph convolutional network with explicit backpropagation, subject-disjoint splits, conventional logistic baselines, node embeddings, graph classification and held-out edge prediction with masked-graph message passing. AI-assisted educational benchmark, not clinical prediction.

**Methods:** GCN · graph pooling · message passing · group-aware evaluation · scikit-learn

[Interactive notebook](./graph-machine-learning/walkthrough.ipynb) · [Implementation](./graph-machine-learning/graph_ml.py)

### [Advanced Diffusion MRI: Crossing Fibers & Probabilistic Tracking](./advanced-diffusion)
Known-response constrained spherical deconvolution in DIPY, a synthetic orthogonal crossing-fiber phantom, comparison with DTI, custom seeded FOD-amplitude sampling, tractogram export and endpoint-connectivity QC. AI-assisted educational implementation, not clinical tractography or iFOD2.

**Methods:** CSD · spherical harmonics · FOD peaks · stochastic tracking · NiBabel

[Interactive notebook](./advanced-diffusion/walkthrough.ipynb) · [Implementation](./advanced-diffusion/crossing.py)

### [Advanced Network Neuroscience](./network-neuroscience)
Synthetic weighted network centrality, virtual lesion perturbation, spectral graph heat diffusion, logistic reaction–diffusion and spatially stratified weight randomization. Includes analytic known-answer tests and reproducible scientific figures. AI-assisted educational models, not clinical predictions.

**Methods:** graph Laplacian · spectral decomposition · reaction–diffusion · spatial null models

[Interactive notebook](./network-neuroscience/walkthrough.ipynb) · [Model implementation](./network-neuroscience/models.py)

### [Longitudinal Imaging-to-Network Analysis](./longitudinal-network)
Integrated synthetic workflow from longitudinal masks through regional occupancy fingerprints, weighted shortest paths and geometry-matched network cost contrasts. Includes distance-threshold sensitivity, explicit matching coverage and known-answer tests. Independently written with AI assistance; not the original unpublished research implementation.

**Methods:** NumPy · SciPy · spatial imaging · weighted graphs · geometry matching · reproducibility

### [Diffusion MRI: Tensor Reconstruction and Structural Connectivity](./diffusion-mri)
End-to-end synthetic diffusion phantom in NIfTI format, DIPY tensor fitting, FA/MD maps, deterministic principal-direction tracking, TCK export, endpoint connectivity, graph metrics, fixed-support weight randomization and QC figures. AI-assisted educational implementation; external-data interface is not clinically validated.

**Methods:** NiBabel · DIPY · diffusion tensor imaging · tractography · network science

[Interactive notebook](./diffusion-mri/walkthrough.ipynb) · [Pipeline](./diffusion-mri/pipeline.py)

### [Structural Connectomics: Spatial Graphs and Lesion Overlap](./connectomics)
Seven executable synthetic-data demonstrations covering geometry-conditioned graph distances, lesion–streamline intersection, alternate network reconstruction comparison, resection perturbation, longitudinal lesion evolution, spatial dose escape and physical-grid QC. AI-assisted educational code, not the original unpublished research pipelines.

[Methods, commands and limitations](./connectomics/EXTENSIONS.md) · [Interactive notebook](./connectomics/walkthrough.ipynb) · [Figure generator](./connectomics/visualize.py)

**Methods:** Python · graph theory · Dijkstra shortest paths · Euclidean matching · streamline geometry · unit testing

### [Biomedical Meta-Analysis Toolkit](./meta-analysis)
Synthetic independent-study risk-ratio meta-analysis with REML, Wald / modified Hartung–Knapp inference, continuity corrections and approximate prediction intervals. AI-assisted educational implementation.

**Methods:** Python · NumPy · SciPy · random-effects modeling · unit tests

[Interactive notebook](./meta-analysis/walkthrough.ipynb) · [Forest plot generator](./meta-analysis/visualize.py)

### [Numerical PDE Benchmarks](./scientific-computing)
AI-assisted educational examples of finite-difference heat diffusion and linear finite-element Poisson modeling, with analytic solutions, sparse solvers, grid convergence, and unit tests.

**Methods:** Python · NumPy · SciPy · numerical analysis · finite differences · finite elements · verification


### 🧠 [MRI Feature Pipeline](https://github.com/sebastian280800-cyber/mri-feature-pipeline)
A reproducible Python demonstration for synthetic 3D brain-MRI generation, preprocessing, quality control, and quantitative region-level feature extraction.

**Methods:** Python · NumPy · 3D image arrays · NIfTI-oriented workflows · quantitative features · automated QC

### ⚡ [Neuromodulation Outcome ML](https://github.com/sebastian280800-cyber/neuromodulation-outcome-ml)
A synthetic-data demonstration of clinical + imaging-derived feature modeling for a neuromodulation-oriented response endpoint.

**Methods:** scikit-learn · leakage-aware preprocessing · cross-validation · ROC/AUC · calibration · permutation importance

### 🔬 [Reproducible Biomedical Pipeline](https://github.com/sebastian280800-cyber/reproducible-biomedical-pipeline)
An auditable biomedical-research workflow with data validation, missingness QC, automated analysis outputs, file hashing, run manifests, and unit tests.

**Methods:** pandas · reproducibility · QA/QC · automated reporting · SHA-256 provenance · pytest

## Technical approach

- Build **reproducible analysis pipelines** rather than one-off scripts
- Keep assumptions, preprocessing, and data provenance explicit
- Separate raw inputs, derived outputs, and analysis code
- Use leakage-aware model evaluation and transparent performance metrics
- Add automated QC and tests where possible
- Keep public repositories free of patient-identifiable or confidential data

## Current focus

I am expanding my technical work at the intersection of **clinical research, quantitative neuroimaging, neuromodulation, and translational machine learning**.

## Portfolio note

The educational examples use synthetic data. The explicitly labeled public benchmark retrieves version-verified public images without committing raw files. No confidential or unpublished patient-level research data are included.
