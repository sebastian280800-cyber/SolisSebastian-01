# Diffusion MRI: tensor reconstruction and structural connectivity

An AI-assisted educational end-to-end pipeline using actual NIfTI and tractogram file formats, DIPY tensor fitting and a synthetic single-fiber phantom. This is not the original clinical research code and is not a validated tractography workflow.

## Methods

1. Generate or load 4D diffusion NIfTI, b-values and FSL-format b-vectors.
2. Validate shared grid, binary masks, gradient dimensions and design rank.
3. Fit a weighted least-squares diffusion tensor with DIPY.
4. Export fractional anisotropy (FA) and mean diffusivity (MD) maps.
5. Integrate principal tensor directions using a simple custom deterministic nearest-neighbor tracker. This is not DIPY's production tracking algorithm.
6. Save RAS+ millimeter streamlines as TCK; count inter-label endpoint assignments in a symmetric connectivity matrix.
7. Report degree, strength, inverse-count weighted global efficiency and endpoint exclusions.

The phantom contains a straight, uniform tensor field and two terminal labels. Known-answer tests exercise reconstruction, physical units, endpoint assignments, disconnected nodes and mismatched grids.

## Run

Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py
python -m unittest -v
python visualize.py
python topology.py
```

Outputs: phantom NIfTI and gradient files, FA/MD NIfTI maps, tracks.tck, connectivity.csv, label_ids.csv, qc.json, figures in PNG and SVG.

## Topological sensitivity and notebook

`topology.py` evaluates a seeded fixed-support weight-shuffling null on a separate synthetic graph. It preserves binary adjacency and the weight distribution but not node strengths. It reports an upper-tail Monte Carlo p-value for global efficiency; it does not implement degree-preserving rewiring or spatially constrained randomization. The two-node phantom itself cannot support this null.

Install `notebook` and launch `python -m notebook walkthrough.ipynb` in this directory for a guided exploration.

## External data (local only)

```bash
python pipeline.py --inputs dwi.nii.gz dwi.bval dwi.bvec mask.nii.gz seeds.nii.gz labels.nii.gz --output local_outputs
```

Inputs must be preprocessed, already aligned on the same positive diagonal physical grid, single-shell, and supplied with correctly oriented voxel-axis gradients. No registration, gradient rotation, susceptibility/motion correction, crossing-fiber reconstruction or anatomical tract filtering is provided. This intentionally restricted interface must not be used as a clinical pipeline. Do not upload patient data or local outputs to GitHub.

Potential open-data extension: the OpenNeuro CS-DSI diffusion protocol comparison dataset (https://openneuro.org/datasets/ds004737/versions/2.0.0; DOI 10.18112/openneuro.ds004737.v2.0.0). Check the exact dataset license and citation before download or reuse. Multi-shell data require selecting a suitable single shell and appropriate preprocessing, spatial alignment and gradient handling. This dataset has not been downloaded or analyzed by this project.

## References

- DIPY documentation: https://docs.dipy.org/stable/
- NiBabel documentation: https://nipy.org/nibabel/
- OpenNeuro data policy: https://docs.openneuro.org/policy/general.html

## Limitations

Tensor direction is not a fiber population in crossing-fiber regions. Streamline counts are sensitive to seeding and tracking settings; they are not axon counts, anatomical ground truth or biological connection strength. The educational graph uses inverse counts as costs. All checked-in examples use synthetic data only.
