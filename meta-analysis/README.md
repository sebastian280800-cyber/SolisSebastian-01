# Biomedical meta-analysis: random-effects risk ratios

AI-assisted educational software using synthetic independent studies. This is a compact methods demonstration, not the original implementation of any manuscript and not a validated clinical analysis package.

## Methods

- Convert 2x2 counts to log risk ratios and sampling variances.
- Omit double-zero and double-all-event rows in this illustrative analysis, reporting omitted row indices.
- Use a 0.5 continuity correction on all four cells when an included row has a zero cell.
- Estimate between-study variance by intercept-only restricted maximum likelihood (REML).
- Use Wald inference for two studies and modified Hartung-Knapp (scale floor of one) for three or more.
- Report an approximate prediction interval for at least four studies.

No correlated effects, multilevel models, subgroup comparisons, publication-bias analyses or clinical inference are implemented. The modified HK convention is a deliberate example choice, not a claim about an existing manuscript's analysis plan. Compare results with an established package before any research use.

## Run

Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python meta.py
python visualize.py
python -m unittest -v
```

Output: outputs/meta.json. Six known-answer or validation tests are supplied. No unpublished data or real study results are included.

## Figures and notebook

`python visualize.py` generates a logarithmic-axis forest plot in PNG and SVG. To explore individual estimates, pooled results and sensitivity exercises, install `notebook` and open [walkthrough.ipynb](walkthrough.ipynb) with `python -m notebook walkthrough.ipynb` from this directory.
