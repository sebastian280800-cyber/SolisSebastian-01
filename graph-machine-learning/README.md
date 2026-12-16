# Graph machine learning on synthetic connectomes

AI-assisted educational software. No clinical data, clinical endpoint, or original manuscript source is included.

## Methods

- Simulate repeated observations of artificial weighted graphs with a controlled node-feature homophily label.
- Partition subjects (not individual visits) into stratified training, validation and held-out test groups.
- Implement a two-layer graph convolutional network in NumPy: symmetric normalized adjacency, self-loops, ReLU, global mean pooling and logistic readout. Train all weights with explicit backpropagation and binary cross entropy.
- Select the epoch on validation loss only. Compare held-out subject-level probabilities with marginal-feature and edge-aware logistic regression baselines. Standardization is fitted on training data only.
- Export ROC AUC, average precision, balanced accuracy, Brier score and test-subject probabilities. Threshold 0.5 is prespecified, not tuned on test data.
- Separately demonstrate link prediction with fixed message-passing features: remove selected positive edges before constructing features, sample true nonedges, fit on training graphs and evaluate on disjoint test graphs. Compare with common-neighbor scores.

## Reproduce

Python 3.10 or 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python graph_ml.py
python visualize.py
```

The output is outputs/graph_ml.json, plus PNG/SVG figures. Install notebook and open walkthrough.ipynb for an interactive explanation.

## Interpretation and limitations

The label was deliberately constructed from local feature homophily. The experiment is a known artificial signal, not evidence of clinical utility or superiority of GNNs. A topology-aware conventional baseline can perform as well or better. Repeated visits are aggregated at the subject level for classification. Link prediction is a separate balanced artificial edge/nonedge task; its average precision does not estimate performance under natural edge prevalence. The link embeddings use fixed propagation, not a trained graph autoencoder. No nested cross-validation, external test cohort, survival modeling, clinical calibration, or biological interpretation is claimed. Do not tune the model after viewing the held-out test scores and then report that same test as independent.

Tests include gradient finite-difference checks, permutation invariance, group separation and removal of held-out edges.
