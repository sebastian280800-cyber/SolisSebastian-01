"""Educational random-effects meta-analysis of independent log risk ratios.

AI-assisted implementation; synthetic studies only. Not a clinical tool.
REML between-study variance; Wald or modified Hartung-Knapp inference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm, t


def log_risk_ratios(studies):
    """Input rows: event_t, total_t, event_c, total_c.

    Exclude double-zero and double-all-event rows from this demonstration.
    Apply 0.5 to all four cells of a remaining row if any cell is zero.
    """
    effects, variances, omitted = [], [], []
    for i, row in enumerate(studies):
        if len(row) != 4 or any(not isinstance(v, (int, np.integer)) for v in row):
            raise ValueError("expected four integer counts")
        et, nt, ec, nc = row
        if nt <= 0 or nc <= 0 or not (0 <= et <= nt and 0 <= ec <= nc):
            raise ValueError("invalid event counts")
        if (et == ec == 0) or (et == nt and ec == nc):
            omitted.append(i)
            continue
        a, b, c, d = map(float, (et, nt-et, ec, nc-ec))
        if min(a,b,c,d) == 0:
            a,b,c,d = (v+.5 for v in (a,b,c,d))
        effects.append(np.log(a/(a+b)) - np.log(c/(c+d)))
        variances.append(1/a-1/(a+b)+1/c-1/(c+d))
    return np.array(effects), np.array(variances), omitted


def random_effects(y, v, alpha=.05):
    """Intercept-only REML with explicit zero-boundary comparison.

    For k=2 use Wald inference; for k>=3 use modified HK (scale floor 1).
    Prediction interval uses a t approximation with k-2 degrees of freedom
    for k>=4. No covariance/cluster correction is implemented.
    """
    y, v = np.asarray(y,float), np.asarray(v,float)
    if (y.ndim != 1 or y.shape != v.shape or len(y)<2
            or not np.isfinite(y).all() or not np.isfinite(v).all()
            or (v<=0).any() or not 0<alpha<1):
        raise ValueError("need >=2 finite independent effects with positive variances")
    k = len(y)

    def profile(tau2):
        w = 1/(v+tau2)
        mean = np.sum(w*y)/w.sum()
        return .5*(np.log(v+tau2).sum()+np.log(w.sum())+np.sum(w*(y-mean)**2))

    upper = max(float(np.var(y, ddof=1)),float(v.max()),1e-8)*100
    fit = minimize_scalar(profile, bounds=(0,upper), method="bounded",
                          options={"xatol":1e-12})
    if not fit.success or fit.x > .99*upper:
        raise RuntimeError("REML optimization failed or reached upper bound")
    tau2 = float(fit.x) if fit.fun < profile(0) else 0.
    w = 1/(v+tau2)
    mu = float(np.sum(w*y)/w.sum())
    q = float(np.sum(w*(y-mu)**2)/(k-1))
    if k == 2:
        se = float(np.sqrt(1/w.sum()))
        critical = float(norm.ppf(1-alpha/2))
        method = "Wald"
    else:
        se = float(np.sqrt(max(1.,q)/w.sum()))
        critical = float(t.ppf(1-alpha/2,k-1))
        method = "modified Hartung-Knapp"
    ci = [mu-critical*se,mu+critical*se]
    pi = None
    if k>=4:
        half = float(t.ppf(1-alpha/2,k-2)*np.sqrt(tau2+se**2))
        pi = [mu-half,mu+half]
    return {"k":k,"log_rr":mu,"rr":float(np.exp(mu)),
            "ci_rr":[float(np.exp(x)) for x in ci],
            "tau_squared":tau2,"inference":method,
            "prediction_interval_rr":[float(np.exp(x)) for x in pi] if pi else None}


def synthetic_example():
    rows = [(10,100,20,100),(15,100,22,100),(8,75,15,80),
            (25,120,28,120),(0,40,5,40),(0,25,0,25)]
    y,v,omitted = log_risk_ratios(rows)
    return {"data":"synthetic independent studies","counts":rows,
            "omitted_row_indices":omitted,"pooled":random_effects(y,v)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/meta.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(synthetic_example(),indent=2,allow_nan=False)+"\n")
