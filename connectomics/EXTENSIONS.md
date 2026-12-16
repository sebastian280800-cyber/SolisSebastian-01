# Computational neuroimaging and structural connectomics

Independent, AI-assisted software demonstrations inspired by computational neuro-oncology research. All data are generated synthetically; none of the code is represented as the original patient-level research implementation.

| Demonstration | Implementation | Method |
|---|---|---|
| Geometry-conditioned network distance | demo.py | Weighted shortest paths and Euclidean matching |
| Lesion–streamline intersection | demo.py | Segment–sphere geometry and weighted edge burden |
| Alternate connectivity reconstruction comparison | networks.py | Edge Jaccard, shared-edge rank correlation and normalized path costs |
| Resection perturbation sensitivity | networks.py | Toy attenuation of edges by intersected streamline fractions |
| Longitudinal lesion evolution | spatial.py | Persistent, resolved and newly involved voxels; Euclidean distance sensitivity |
| Spatial dose escape | spatial.py | Synthetic dose thresholds and new lesion territory |
| Imaging grid quality control | spatial.py | Binary mask, physical grid, affine and voxel-spacing checks |

## Reproduce

From this folder, using Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python networks.py
python spatial.py
python visualize.py
python -m unittest discover -v
```

Outputs: outputs/demo.json, outputs/networks.json, outputs/spatial.json.

## Figures and interactive notebook

Run `python visualize.py` to generate four figures in PNG (300 dpi) and SVG formats in `outputs/figures/`. The figures report synthetic geometry-matched distances, spatial sensitivity, dose thresholds, and network perturbation. For an interactive walkthrough, install Jupyter with `python -m pip install notebook` and run `python -m notebook walkthrough.ipynb` from this directory. The notebook includes exercises and explicit interpretation limits.

## Interpretation and limitations

- Graph cost uses inverse positive weights; zero denotes no edge. For between-network path comparisons each matrix is scaled by its median positive edge weight. Node correspondence is assumed, not inferred.
- Shared-edge rank correlation is conditional on edges present in both matrices. It is not evidence that two tractography algorithms are equivalent.
- Resection sensitivity is geometric and hypothetical; it does not predict surgical or functional outcomes. Unmodeled edges remain unchanged.
- Imaging masks must already share an orthogonal physical grid. The code does not perform registration, segmentation, or tractography. Distances are between voxel centers and the baseline mask.
- Dose escape uses a toy dose distribution, not a treatment plan. Thresholds are illustrative only.
- No manuscript results, clinical images, patient identifiers, or institutional datasets are included.

See test_demo.py and test_extensions.py for known-answer and edge-case tests. Review the code and rerun the tests before using it as an interview sample. AI assistance is disclosed; this is not evidence of sole authorship.
