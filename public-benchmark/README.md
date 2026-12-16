# Public neuroimaging benchmark: anatomical MRI quality control

AI-assisted reproducible software. The public-data mode targets OpenNeuro ds000114, version 1.0.2, a test–retest fMRI dataset including anatomical T1-weighted MRI. The two selected images are sub-01 ses-test and ses-retest T1w. This is a small real-image I/O and resampling benchmark, not a structural connectome or tumor study.

## Data provenance

- Dataset: A test-retest fMRI dataset for motor, language and spatial attention functions.
- Authors: Gorgolewski KJ, Storkey A, Bastin ME, Whittle IR, Wardlaw JM, Pernet CR.
- DOI: https://doi.org/10.18112/openneuro.ds000114.v1.0.2
- Version metadata and CC0 license: https://github.com/OpenNeuroDatasets/ds000114/blob/1.0.2/dataset_description.json
- Original data paper: https://doi.org/10.1186/2047-217X-2-6
- Public object store: https://s3.amazonaws.com/openneuro.org/ds000114/

The public mode clones the versioned metadata repository, confirms the tag, license and DOI, extracts the expected size and checksum from the pinned git-annex file pointers, and verifies each downloaded object. The S3 path itself is not version-pinned; a mismatch fails closed. It records SHA-256, metadata commit and source paths. Raw images remain in ignored cache/ and are not committed or included in CI artifacts.

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python benchmark.py
python benchmark.py --public --output outputs/public_benchmark.json
```

The default execution uses a synthetic linear-intensity fixture and needs no internet. The public execution requires Git and network access, and must complete successfully before reporting real-data metrics. If upstream retrieval or verification fails, no synthetic result is substituted.

## Metrics

Reorientation to canonical RAS voxel axes, shape, voxel spacing, finite-value validation, positive intensity percentiles, positive voxel fraction and normalized RMSE after 2x linear downsampling and upsampling. The roundtrip excludes unsupported terminal planes and evaluates positive source voxels. No cross-session registration, tissue segmentation, anatomical alignment, reliability coefficient, DWI reconstruction or clinical inference is implemented. Intensity values are arbitrary scanner units, not calibrated biomarkers. Separate-session QC is not a test–retest reproducibility estimate.

## Release status

Public metadata and CC0 license were confirmed. [Workflow run 1](https://github.com/sebastian280800-cyber/sebastian280800-cyber/actions/runs/49728432437) completed successfully, including image retrieval, pinned-checksum verification, computation and upload of the JSON summary. The summary artifact is available from the run while retained; its numerical values were not separately inspected in the portfolio audit. This does not establish clinical validity or test–retest reliability.

## Candidate extensions (not analyzed)

- OpenNeuro ds004737, CS-DSI diffusion protocol comparison: https://doi.org/10.18112/openneuro.ds004737.v2.0.0. Requires verified version, appropriate preprocessed diffusion data, gradient handling and a separate protocol.
- Public neuro-oncology datasets require independent access/license review and a validated segmentation/registration pipeline before use.
