"""Compare two synthetic structural-connectivity matrices and perturb edges.

AI-assisted demonstration. Does not reconstruct diffusion tractography.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from demo import shortest_paths, lesion_edge_burden


def validate_matrix(matrix):
    w = np.asarray(matrix, float)
    if (w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] < 2
            or not np.isfinite(w).all() or (w < 0).any()
            or not np.allclose(w, w.T, atol=1e-12, rtol=0)
            or not np.all(np.diag(w) == 0)):
        raise ValueError("expected symmetric nonnegative square matrix with zero diagonal")
    return (w + w.T) / 2


def compare_networks(first, second, sources=(0,)):
    """Compare aligned matrices in shared node order; normalize positive weights by median."""
    sources = tuple(sources)
    a, b = validate_matrix(first), validate_matrix(second)
    if a.shape != b.shape:
        raise ValueError("matrix shape mismatch")
    idx = np.triu_indices(a.shape[0], k=1)
    x, y = a[idx], b[idx]
    shared, union = (x > 0) & (y > 0), (x > 0) | (y > 0)
    rho = None
    if shared.sum() >= 2 and np.ptp(x[shared]) > 0 and np.ptp(y[shared]) > 0:
        rho = float(spearmanr(x[shared], y[shared]).statistic)
    da, db = [], []
    for w in (a, b):
        positive = w[w > 0]
        scaled = w / np.median(positive) if positive.size else w
        distances = np.array(shortest_paths(scaled.tolist(), sources))
        if not da:
            da = distances.tolist()
        else:
            db = distances.tolist()
    da, db = np.array(da), np.array(db)
    mask = np.isfinite(da) & np.isfinite(db)
    mask[list(sources)] = False
    return {"shared_edges": int(shared.sum()), "union_edges": int(union.sum()),
            "edge_jaccard": float(shared.sum()/union.sum()) if union.any() else None,
            "shared_edge_spearman": rho,
            "reachable_non_source_in_both": int(mask.sum()),
            "median_abs_normalized_path_cost_difference": float(np.median(abs(da[mask]-db[mask]))) if mask.any() else None}


def resection_perturbation(weights, streamlines, center, radius, sources=(0,)):
    """Toy edge attenuation by streamline intersection fraction; not surgical prediction."""
    w = validate_matrix(weights)
    burden = lesion_edge_burden(streamlines, center, radius)
    changed = w.copy()
    for row in burden:
        i, j = row["edge"]
        if not (0 <= i < len(w) and 0 <= j < len(w)) or w[i, j] <= 0:
            raise ValueError("streamline edge missing from network")
        changed[i, j] = changed[j, i] = w[i, j] * (1 - row["intersection_fraction"])
    before = shortest_paths(w.tolist(), sources)
    after = shortest_paths(changed.tolist(), sources)
    return {"edge_overlap": burden,
            "lost_reachability": [i for i, (a, b) in enumerate(zip(before, after)) if math.isfinite(a) and not math.isfinite(b)],
            "cost_changes": [b-a if math.isfinite(a) and math.isfinite(b) else None for a,b in zip(before,after)]}


def synthetic_example():
    first = [[0, 2, 1, 0], [2, 0, 3, 0], [1, 3, 0, 2], [0, 0, 2, 0]]
    second = [[0, 4, 0, 0], [4, 0, 5, 1], [0, 5, 0, 3], [0, 1, 3, 0]]
    tracts = [(0, 1, 1., [(-2,0,0),(2,0,0)]),
              (0, 1, 1., [(-2,2,0),(2,2,0)]),
              (0, 2, 1., [(-2,3,0),(2,3,0)])]
    return {"data": "synthetic alternate connectivity matrices and polylines",
            "comparison": compare_networks(first, second),
            "resection_radius_sensitivity": [{"radius": r, **resection_perturbation(first, tracts, (0,0,0), r)}
                                             for r in (0.5, 1.5, 2.5)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/networks.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(synthetic_example(), indent=2, allow_nan=False) + "\n")
