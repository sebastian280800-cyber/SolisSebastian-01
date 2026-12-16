"""Reproducible figures from synthetic connectomics demonstrations."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from demo import synthetic_example as graph_demo
from networks import synthetic_example as network_demo
from spatial import synthetic_example as spatial_demo


def figures(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    graph = graph_demo()
    spatial = spatial_demo()
    network = network_demo()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})

    rows = [r for r in graph["distance_analysis"] if r["status"] == "ok"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    for i, row in enumerate(rows):
        a, b = row["observed_network_cost"], row["expected_network_cost"]
        ax.plot([i,i],[a,b], color=".6", linewidth=1.5)
    ax.scatter(x, [r["observed_network_cost"] for r in rows], marker="o",
               color="#24455b", label="Observed")
    ax.scatter(x, [r["expected_network_cost"] for r in rows], marker="s",
               facecolors="white", edgecolors="#24455b", label="Matched control mean")
    ax.set_xticks(x, [f"Node {r['target']}" for r in rows])
    ax.set_ylabel("Weighted network cost")
    ax.set_title("Geometry-matched network distance (synthetic)")
    ax.legend(frameon=False)
    fig.savefig(output / "network_distance.png")
    fig.savefig(output / "network_distance.svg")
    plt.close(fig)

    rows = spatial["evolution"]["distance_sensitivity"]
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    ax.plot([r["threshold_mm"] for r in rows],
            [100*r["fraction_of_new"] for r in rows], "o-", color="#24455b")
    ax.set(xlabel="Distance beyond baseline mask (mm)",
           ylabel="New territory beyond threshold (%)", ylim=(0,105),
           title="Longitudinal spatial sensitivity (synthetic)")
    fig.savefig(output / "spatial_sensitivity.png")
    fig.savefig(output / "spatial_sensitivity.svg")
    plt.close(fig)

    rows = spatial["dose_escape"]
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    ax.plot([r["threshold_gy"] for r in rows],
            [100*r["fraction_of_new"] for r in rows], "s-", color="#24455b")
    ax.set(xlabel="Illustrative dose threshold (Gy)",
           ylabel="New territory below threshold (%)", ylim=(0,105),
           title="Dose distribution sensitivity (synthetic)")
    fig.savefig(output / "dose_escape.png")
    fig.savefig(output / "dose_escape.svg")
    plt.close(fig)

    rows = network["resection_radius_sensitivity"]
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    ax.plot([r["radius"] for r in rows], [len(r["lost_reachability"]) for r in rows],
            "o-", color="#24455b")
    ax.set(xlabel="Simulated sphere radius (arbitrary units)",
           ylabel="Nodes losing reachability", title="Network perturbation (synthetic)")
    ax.set_yticks(range(max(len(r["lost_reachability"]) for r in rows)+1))
    fig.savefig(output / "network_perturbation.png")
    fig.savefig(output / "network_perturbation.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    figures(parser.parse_args().output_dir)
