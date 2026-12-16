# Research software portfolio — quick start

This guide accompanies synthetic, AI-assisted educational software. It does not assert sole authorship or reproduce unpublished clinical research.

## Start here

Three related computational neuroimaging projects:

| Project | Core question | Entry point |
|---|---|---|
| [Longitudinal imaging-to-network](../longitudinal-network) | How can spatial changes be related to network distances? | pipeline.py |
| [Diffusion MRI](../diffusion-mri) | How can diffusion signals be mapped to tensor metrics and endpoint connectivity? | pipeline.py |
| [Structural connectomics](../connectomics) | How do weighted graph paths and lesion overlap behave? | demo.py, networks.py, spatial.py |

Complementary projects: [meta-analysis](../meta-analysis), [numerical PDEs](../scientific-computing), [MRI features](https://github.com/sebastian280800-cyber/mri-feature-pipeline), [neuromodulation ML](https://github.com/sebastian280800-cyber/neuromodulation-outcome-ml), [biomedical reproducibility](https://github.com/sebastian280800-cyber/reproducible-biomedical-pipeline).

## Local setup (macOS or Linux)

Install Git and Python 3.10 or 3.12. Confirm `git --version` and `python3 --version`. If you already have a clone, use `git pull` from its root instead of cloning again.

```bash
cd ~/Desktop
git clone https://github.com/sebastian280800-cyber/sebastian280800-cyber.git
cd sebastian280800-cyber
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## One-command runner

From the root, use `python run_portfolio.py --tests-only` for all ten local modules, or `python run_portfolio.py --project longitudinal-network` for tests and outputs of one module. No external downloads occur unless `--public` is explicitly enabled. The runner records command exit codes in outputs/portfolio_run.json. See [verification scope](VERIFICATION.md) for which checks were previously executed.

## Reproduce the synthetic examples

From the root (each command uses a subshell, leaving your current directory unchanged):

```bash
(cd connectomics && python -m unittest discover -v && python demo.py && python networks.py && python spatial.py && python visualize.py)
(cd meta-analysis && python -m unittest discover -v && python meta.py && python visualize.py)
(cd diffusion-mri && python -m unittest discover -v && python pipeline.py && python topology.py && python visualize.py)
(cd longitudinal-network && python -m unittest discover -v && python pipeline.py)
(cd network-neuroscience && python -m unittest discover -v && python models.py && python visualize.py)
(cd advanced-diffusion && python -m unittest discover -v && python crossing.py && python visualize.py)
(cd graph-machine-learning && python -m unittest discover -v && python graph_ml.py && python visualize.py)
(cd connectome-prediction && python -m unittest discover -v && python survival.py && python visualize.py)
(cd public-benchmark && python -m unittest discover -v && python benchmark.py)
```

Outputs are written in each project's outputs/ folder. The tests are software checks, not clinical validation. Do not add clinical files or identifiers to Git.

## Public-data benchmark (optional)

From the root, run `(cd public-benchmark && python benchmark.py --public --output outputs/public_benchmark.json)` to download the version-checked CC0 OpenNeuro T1w pair. Git and internet access are required. Raw files remain in the ignored cache directory. If retrieval fails, do not substitute synthetic results or claim real-data validation.

## Explore notebooks

```bash
cd diffusion-mri
python -m notebook walkthrough.ipynb
```

Use Run All, then modify one parameter at a time. The connectomics and meta-analysis folders have their own walkthrough notebooks. To use Jupyter from another project, return to the repository root and enter that project's directory.

## Inspect automated results

Open [Actions](https://github.com/sebastian280800-cyber/sebastian280800-cyber/actions), choose a successful Portfolio software checks run, and download the available portfolio-outputs artifacts. These contain generated synthetic outputs and executed notebooks. Artifacts are subject to GitHub's retention period. A queued run is not a passing run.

## Basic Git routine

```bash
git status
git pull
git log -5 --oneline
git switch -c practice/my-first-change
```

Edit only a synthetic example, run tests, and inspect changes with `git diff`. Stage only the specific file you intend to commit, then use `git commit -m "Describe the change"`. Do not stage outputs or patient data. Push your practice branch only if you intend to publish its contents. Keep the main branch unchanged while practicing.

## Technical explanation

For every project, be prepared to explain the scientific question, data representation, algorithm, assumptions, test cases, limitations and one proposed improvement. Review the actual implementation before claiming proficiency or authorship. See [the interview guide](INTERVIEW_PREP.md).
