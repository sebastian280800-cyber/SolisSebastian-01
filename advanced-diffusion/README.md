# Crossing-fiber CSD and probabilistic tractography

AI-assisted educational code using a fully synthetic, noiseless, single-shell crossing-fiber phantom. No original research code or patient data.

## Methods

- Generate 96 diffusion directions at b=2000 s/mm² and three b0 volumes.
- Simulate two orthogonal prolate tensor compartments and their equal signal mixture.
- Use the known single-fiber response in DIPY constrained spherical deconvolution (CSD), SH order 8.
- Evaluate FOD samples on a symmetric sphere, extract angular peaks, and compare with a single-tensor fit.
- Perform seeded stochastic bidirectional tracking by sampling nonnegative FOD amplitudes with a forward angular constraint and nearest-neighbor integration.
- Count endpoint connections between four synthetic terminal labels, report unassigned and off-axis connections, and export NIfTI, TCK and CSV files.

The custom tracker is not DIPY's production probabilistic direction getter or MRtrix iFOD2. Discrete FOD amplitude sampling is not calibrated uncertainty. The phantom uses a known response and does not estimate tissue fractions or model noise, partial-volume complexity, motion, distortion or anatomy. The tracker can produce false connections; endpoint counts are descriptive, not ground truth.

## Run

Python 3.10 or 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python crossing.py
python visualize.py
```

Outputs are written to outputs/. Use `python crossing.py --seed 7 --tracks 300 --output outputs/seed7` to explore random-seed and sampling sensitivity. The notebook provides an interactive walkthrough.

## References

- DIPY CSD reference: https://docs.dipy.org/stable/reference/dipy.reconst.html
- DIPY direction reference: https://docs.dipy.org/stable/reference/dipy.direction.html

No clinical validation is claimed. Review the code and tests before using it as a software sample.
