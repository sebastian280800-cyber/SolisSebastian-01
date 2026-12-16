"""Forest plot for the synthetic independent-study meta-analysis."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from meta import synthetic_example, log_risk_ratios


def forest_plot(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = synthetic_example()
    y,v,omitted = log_risk_ratios(result["counts"])
    labels = [f"Synthetic study {i+1}" for i in range(len(result["counts"])) if i not in omitted]
    rr = np.exp(y)
    lo,hi = np.exp(y-norm.ppf(.975)*np.sqrt(v)),np.exp(y+norm.ppf(.975)*np.sqrt(v))
    pooled = result["pooled"]
    fig,ax = plt.subplots(figsize=(7,4.2),layout="constrained")
    positions = np.arange(len(y),0,-1)
    ax.errorbar(rr,positions,xerr=[rr-lo,hi-rr],fmt="s",color="black",capsize=2)
    l,h = pooled["ci_rr"]
    ax.fill([l,pooled["rr"],h,pooled["rr"]],[0,.18,0,-.18],color="#24455b")
    ax.axvline(1,linestyle="--",color=".6")
    ax.set_xscale("log")
    ax.set_yticks([*positions,0],[*labels,"Random effects (REML)"])
    ax.set(xlabel="Risk ratio (95% CI)",title="Synthetic meta-analysis — demonstration only")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.savefig(output/"forest.png",dpi=300)
    fig.savefig(output/"forest.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs/figures"))
    forest_plot(parser.parse_args().output_dir)
