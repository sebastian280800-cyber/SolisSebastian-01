# Longitudinal imaging-to-network analysis

Integrated AI-assisted educational example linking longitudinal binary lesion masks, spatial sensitivity, regional fingerprints and geometry-matched structural-network cost. This project uses invented data and a simplified independent estimator. It is not the original implementation of a research manuscript.

## Workflow

1. Generate an artificial volumetric atlas and longitudinal masks.
2. Identify newly involved territory using set difference and voxel-center Euclidean distance thresholds.
3. Convert occupied voxels into normalized regional occupancy fingerprints.
4. Compute inverse-weight shortest-path distances on a synthetic structural graph.
5. Compare fingerprint-weighted source-to-target network cost against mean costs of control regions within an explicit physical-distance tolerance.
6. Report matched and unmatched target mass rather than silently treating incomplete matching as full coverage.
7. Repeat across nested distance thresholds.

## Run

Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py
python -m unittest -v
```

The JSON output is written to outputs/longitudinal.json. Every value is simulated.

## Important distinction

Regional voxel occupancy is not lesion-induced disconnectivity. This example does not implement NeMo/ChaCo, registration, normative atlas reconstruction, subject-specific tractography, a published geometry-null method, or clinical inference. The synthetic result cannot be used to make claims about glioblastoma or patient outcomes. This is an independently written, AI-assisted demonstration of reusable computational concepts.

## Research software release

An authentic research-code release requires access to the original scripts, confirmation of authorship and sharing rights, removal of confidential paths and clinical data, a reproducible public example, independent verification against the original intended behavior, and explicit documentation of differences. No unpublished study results or source files are included here.
