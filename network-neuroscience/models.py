"""Advanced graph analysis and diffusion on fully synthetic networks.

AI-assisted educational implementation; no clinical data or biological validation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist


def adjacency(matrix):
    w = np.asarray(matrix, float)
    if (w.ndim != 2 or w.shape[0] != w.shape[1] or len(w) < 2
            or not np.isfinite(w).all() or (w < 0).any()
            or not np.allclose(w, w.T, atol=1e-12, rtol=0)
            or np.any(np.diag(w))):
        raise ValueError("expected symmetric nonnegative adjacency with zero diagonal")
    return (w + w.T) / 2


def network_metrics(matrix):
    """Inverse-weight path metrics; unreachable pairs contribute zero efficiency."""
    w = adjacency(matrix)
    n = len(w)
    cost = np.divide(1., w, out=np.zeros_like(w), where=w > 0)
    d = shortest_path(cost, directed=False)
    inv = np.divide(1., d, out=np.zeros_like(d), where=np.isfinite(d) & (d > 0))
    degree = (w > 0).sum(axis=1)
    strength = w.sum(axis=1)
    local = inv.sum(axis=1) / (n-1)
    eigval, eigvec = eigh(w)
    # Eigenvector centrality is not unique when the dominant eigenvalue is repeated.
    unique = eigval[-1] > 0 and not np.isclose(eigval[-1], eigval[-2], rtol=1e-8, atol=1e-12)
    eigenvector = np.abs(eigvec[:, -1]).tolist() if unique else None
    return {"degree": degree.tolist(), "strength": strength.tolist(),
            "nodal_efficiency": local.tolist(), "eigenvector_centrality_l2": eigenvector,
            "global_efficiency": float(local.mean()),
            "reachable_pair_fraction": float(np.count_nonzero(inv)/(n*(n-1)))}


def virtual_lesion(matrix, nodes):
    """Isolate specified nodes while preserving the original graph denominator."""
    w = adjacency(matrix)
    nodes = sorted(set(nodes))
    if not nodes or any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(w) for i in nodes):
        raise ValueError("invalid lesion nodes")
    before = network_metrics(w)
    changed = w.copy()
    changed[nodes, :] = 0
    changed[:, nodes] = 0
    after = network_metrics(changed)
    base, final = before["global_efficiency"], after["global_efficiency"]
    return {"isolated_nodes": [int(i) for i in nodes],
            "baseline_efficiency": base, "post_lesion_efficiency": final,
            "absolute_efficiency_loss": base-final,
            "relative_efficiency_loss": (base-final)/base if base else None,
            "lost_reachable_pair_fraction": before["reachable_pair_fraction"]-after["reachable_pair_fraction"]}


def heat_diffusion(matrix, initial, times, diffusivity=1.0):
    """Solve dx/dt = -k L x exactly for a symmetric graph Laplacian.

    L = diag(strength) - W. Conserves total mass on this undirected graph.
    Arbitrary model units; no biological calibration.
    """
    w = adjacency(matrix)
    x = np.asarray(initial, float)
    t = np.asarray(times, float)
    if (x.shape != (len(w),) or not np.isfinite(x).all() or (x < 0).any()
            or t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (t < 0).any()
            or not np.isfinite(diffusivity) or diffusivity < 0):
        raise ValueError("invalid initial state, times or diffusion coefficient")
    lap = np.diag(w.sum(axis=1)) - w
    eigval, eigvec = eigh(lap)
    eigval = np.maximum(eigval, 0.)
    coeff = eigvec.T @ x
    states = (np.exp(-diffusivity*t[:, None]*eigval[None, :])*coeff) @ eigvec.T
    return states


def reaction_diffusion(matrix, initial, duration, steps, diffusivity=.2, growth=.3):
    """Illustrative graph reaction-diffusion with logistic growth and capacity 1.

    Lie splitting: exact heat step, then exact local logistic step.
    No fitted parameters or clinical predictions. Step refinement is essential.
    """
    w = adjacency(matrix)
    x = np.asarray(initial, float).copy()
    if (x.shape != (len(w),) or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any()
            or not isinstance(steps, int) or steps < 1
            or not np.isfinite(duration) or duration < 0
            or not np.isfinite(diffusivity) or diffusivity < 0
            or not np.isfinite(growth) or growth < 0):
        raise ValueError("invalid state or simulation parameters")
    dt = duration/steps
    lap = np.diag(w.sum(axis=1))-w
    ev, u = eigh(lap)
    propagator = (u*np.exp(-diffusivity*dt*np.maximum(ev,0))) @ u.T
    out = [x.copy()]
    for _ in range(steps):
        # Clipping only removes floating-point excursions from the invariant interval.
        x = np.clip(propagator @ x, 0, 1)
        x = np.divide(x, x+(1-x)*np.exp(-growth*dt), out=np.zeros_like(x), where=x>0)
        out.append(x.copy())
    return np.asarray(out)


def spatial_weight_null(matrix, coords, boundaries, repetitions=199, seed=42):
    """Shuffle positive weights within Euclidean edge-length bins.

    Preserves adjacency and the multiset of weights in each distance bin.
    Does not preserve strength, spatially rewire edges, or guarantee biological validity.
    """
    w = adjacency(matrix)
    xyz, bins = np.asarray(coords,float), np.asarray(boundaries,float)
    if (xyz.shape != (len(w),3) or not np.isfinite(xyz).all()
            or bins.ndim != 1 or not np.isfinite(bins).all() or (bins < 0).any()
            or (np.diff(bins)<=0).any() or not isinstance(repetitions,int) or repetitions<1):
        raise ValueError("invalid geometry, bins or repetitions")
    i,j = np.where(np.triu(w,1)>0)
    vals = w[i,j]
    groups = np.digitize(np.linalg.norm(xyz[i]-xyz[j],axis=1),bins)
    partitions = [np.flatnonzero(groups==k) for k in np.unique(groups)]
    if not any(len(p)>1 and np.ptp(vals[p])>0 for p in partitions):
        raise ValueError("no nontrivial within-bin weight permutation")
    rng = np.random.default_rng(seed)
    observed = network_metrics(w)["global_efficiency"]
    scores = []
    for _ in range(repetitions):
        shuffled = vals.copy()
        for p in partitions:
            shuffled[p] = rng.permutation(vals[p])
        null = np.zeros_like(w)
        null[i,j] = null[j,i] = shuffled
        scores.append(network_metrics(null)["global_efficiency"])
    scores = np.asarray(scores)
    return {"observed_efficiency": observed, "null_mean": float(scores.mean()),
            "null_quantiles": np.quantile(scores,[.025,.5,.975]).tolist(),
            "upper_tail_p": float((1+np.count_nonzero(scores>=observed-1e-12))/(repetitions+1)),
            "repetitions": repetitions, "seed": seed, "bin_boundaries": bins.tolist(),
            "edges_per_bin": np.bincount(groups,minlength=len(bins)+1).tolist()}


def synthetic_graph():
    coords = np.array([(i,j,0.) for i in range(4) for j in range(4)],float)
    d = cdist(coords,coords)
    w = np.zeros_like(d)
    i,j = np.where(np.triu(np.isclose(d,1),1))
    rng = np.random.default_rng(42)
    w[i,j] = w[j,i] = rng.uniform(.5,2,len(i))
    for a,b,weight in [(0,10,1.5),(3,9,.8),(5,15,2.1)]:
        w[a,b] = w[b,a] = weight
    return w, coords


def example():
    w,xyz = synthetic_graph()
    metrics = network_metrics(w)
    hub = int(np.argmax(metrics["strength"]))
    peripheral = int(np.argmin(metrics["strength"]))
    x = np.zeros(len(w)); x[0] = .8
    times = np.linspace(0,5,21)
    heat = heat_diffusion(w,x,times,.2)
    growth = reaction_diffusion(w,x,5,100)
    return {"data":"synthetic weighted graph; model units",
            "network":metrics,"coordinates":xyz.tolist(),
            "hub_lesion":virtual_lesion(w,[hub]),
            "peripheral_lesion":virtual_lesion(w,[peripheral]),
            "heat_times":times.tolist(),"heat_states":heat.tolist(),
            "reaction_times":np.linspace(0,5,101).tolist(),"reaction_states":growth.tolist(),
            "spatial_null":spatial_weight_null(w,xyz,[1.5,3.5])}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("outputs/network_models.json"))
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(example(),indent=2,allow_nan=False)+"\n")
