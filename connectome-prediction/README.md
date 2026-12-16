# Connectome-based predictive modeling: synthetic survival benchmark

AI-assisted educational code. All subjects, survival times and network features are invented. No original manuscript code, patient records or clinically validated model is included.

## Design

Three prespecified feature blocks: clinical (age and performance), clinical + imaging (log-volume), and multimodal (plus synthetic weighted graph strength and inter-module connectivity fraction). Artificial event times deliberately depend on an underlying network-related variable. Independent right censoring and missing feature values are simulated.

- Ridge-penalized Cox proportional hazards with Breslow ties, analytic gradient and L-BFGS-B.
- Training-only median imputation and standardization.
- Five outer stratified folds and three inner folds. The inner mean Harrell C selects the penalty; ties favor stronger regularization. Outer test subjects are never used to fit or select models.
- Breslow baseline cumulative hazard fitted on the outer training fold; 12-month-model horizon predicted on held-out subjects.
- Harrell C within each outer test fold, IPCW Brier at the fixed horizon using the outer-training censoring Kaplan–Meier estimate, and descriptive pooled out-of-fold calibration groups (observed risk estimated by within-group Kaplan–Meier).
- Paired fold differences in C and Brier between multimodal and clinical + imaging models; no inferential claim or confidence interval from dependent folds.

## Run

Python 3.10 or 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python survival.py
python visualize.py
```

Outputs: outputs/survival.json with fold assignments, selected penalties, fold metrics, held-out risk predictions, calibration summaries and paired differences; figures in PNG and SVG. Open walkthrough.ipynb after installing notebook.

## Limitations

The simulated data-generating mechanism favors a network-related signal; differences do not demonstrate real incremental prognostic utility. This is internal validation, not external validation. Cox proportional hazards, independent censoring and training-to-test transfer of the censoring distribution are assumptions; no proportional-hazards diagnostic, competing-risks analysis, clinical decision curve or covariate-dependent censoring model is implemented. The calibration groups are descriptive, with no uncertainty bands. Harrell C may be sensitive to censoring. Brier estimates are withheld if the training censoring curve lacks support at the chosen horizon. The model uses ridge regularization rather than hard variable selection. No clinical interpretation of coefficients or individual risk is warranted.
