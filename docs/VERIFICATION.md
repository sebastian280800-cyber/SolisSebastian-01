# Portfolio verification and scope

## Verified runs

- [Core suite, run 18](https://github.com/sebastian280800-cyber/sebastian280800-cyber/actions/runs/49728447870): successful on Python 3.10 and 3.12. Covers 77 unit tests across nine modules, CLI examples, figures and seven executed notebooks.
- [Public MRI benchmark, run 1](https://github.com/sebastian280800-cyber/sebastian280800-cyber/actions/runs/49728432437): successful on Python 3.12, including synthetic tests, retrieval and integrity verification of OpenNeuro ds000114 v1.0.2 T1w images, QC/resampling computation and upload of JSON summary. Raw images were excluded from the artifact. Metrics were not independently reviewed in this audit.
- Numerical PDE module and three separate companion repositories: READMEs inspected; previous examples documented; not included in the above 77 tests. New local runner includes the PDE module, but its execution is not part of run 18.

## Project index

| Project | Evidence / data |
|---|---|
| [Structural connectomics](../connectomics) | Synthetic; core CI |
| [Biomedical meta-analysis](../meta-analysis) | Synthetic; core CI |
| [Diffusion MRI](../diffusion-mri) | Synthetic; core CI |
| [Longitudinal imaging-to-network](../longitudinal-network) | Synthetic; core CI |
| [Advanced network neuroscience](../network-neuroscience) | Synthetic; core CI |
| [Advanced diffusion](../advanced-diffusion) | Synthetic; core CI |
| [Graph machine learning](../graph-machine-learning) | Synthetic; core CI |
| [Connectome prediction](../connectome-prediction) | Synthetic; core CI |
| [Public MRI benchmark](../public-benchmark) | Synthetic fixture in core CI; separately verified CC0 real-image run |
| [Numerical PDEs](../scientific-computing) | Analytic benchmarks; prior documented tests |
| [MRI features](https://github.com/sebastian280800-cyber/mri-feature-pipeline) | Synthetic; prior documented output |
| [Neuromodulation ML](https://github.com/sebastian280800-cyber/neuromodulation-outcome-ml) | Synthetic; prior documented output |
| [Biomedical reproducibility](https://github.com/sebastian280800-cyber/reproducible-biomedical-pipeline) | Synthetic; prior documented output |

## Reviewer path

Start with one relevant project and its limitations, then inspect code, tests and the matching workflow artifacts. For a computational neuroimaging reviewer, start with longitudinal-network, advanced-diffusion and network-neuroscience. For a quantitative methods reviewer, consider graph-machine-learning or connectome-prediction.

## Provenance and publication boundary

The public portfolio contains AI-assisted educational examples, not original unpublished clinical research code. A successful run verifies the stated software checks, not clinical validity or sole authorship. The public benchmark demonstrates anatomical MRI I/O and resampling on two images only; it does not validate tractography, tumor models or test-retest reliability.

Original research software is not integrated because the original source files and explicit release permissions have not been supplied. See [release checklist](RESEARCH_RELEASE_CHECKLIST.md) and [local intake guide](ORIGINAL_CODE_INTAKE.md). No broad license is assigned to the profile repository by this audit.
