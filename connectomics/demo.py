"""Synthetic structural-network demonstrations; not a clinical analysis.

AI-assisted educational implementation. No patient or atlas data.
Python 3.10+; standard library only.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
from pathlib import Path


def shortest_paths(weights, sources):
    """Multi-source Dijkstra on a symmetric nonnegative adjacency matrix.

    Zero denotes absent connection; positive weights become inverse costs.
    Returns infinity for unreachable nodes.
    """
    n = len(weights)
    if not n or any(len(row) != n for row in weights):
        raise ValueError("weights must be a nonempty square matrix")
    for i, row in enumerate(weights):
        for j, w in enumerate(row):
            if not math.isfinite(w) or w < 0 or w != weights[j][i]:
                raise ValueError("weights must be finite, symmetric, nonnegative")
            if i == j and w != 0:
                raise ValueError("diagonal must be zero")
    sources = set(sources)
    if not sources or any(not isinstance(i, int) or not 0 <= i < n for i in sources):
        raise ValueError("invalid sources")
    distances = [math.inf] * n
    queue = []
    for i in sorted(sources):
        distances[i] = 0.0
        heapq.heappush(queue, (0.0, i))
    while queue:
        cost, i = heapq.heappop(queue)
        if cost > distances[i]:
            continue
        for j, weight in enumerate(weights[i]):
            if weight > 0:
                candidate = cost + 1.0 / weight
                if candidate < distances[j]:
                    distances[j] = candidate
                    heapq.heappush(queue, (candidate, j))
    return distances


def geometry_matched_distance(coords, weights, sources, targets, tolerance=0.5):
    """Compare target network cost with controls at similar Euclidean distance.

    All source and target nodes are excluded from the control pool.
    Unreachable targets or targets without reachable matches are reported, not
    silently imputed. Positive expected-minus-observed means lower observed cost.
    Node-level educational analogy, not a reproduction of a patient-level method.
    """
    sources, targets = set(sources), set(targets)
    if (len(coords) != len(weights) or not coords
            or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in coords)
            or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError("invalid geometry or tolerance")
    if not targets or sources & targets or any(not isinstance(i, int) or not 0 <= i < len(coords) for i in targets):
        raise ValueError("targets must be valid and disjoint from sources")
    costs = shortest_paths(weights, sources)
    euclidean = [min(math.dist(p, coords[s]) for s in sources) for p in coords]
    rows = []
    for t in sorted(targets):
        matches = [j for j in range(len(coords))
                   if j not in sources | targets
                   and abs(euclidean[j] - euclidean[t]) <= tolerance
                   and math.isfinite(costs[j])]
        observed = costs[t]
        expected = sum(costs[j] for j in matches) / len(matches) if matches else None
        valid = math.isfinite(observed) and expected is not None
        rows.append({
            "target": t, "euclidean_distance": euclidean[t],
            "observed_network_cost": observed if math.isfinite(observed) else None,
            "matched_control_nodes": matches,
            "expected_network_cost": expected,
            "expected_minus_observed": expected - observed if valid else None,
            "status": "ok" if valid else ("unreachable_target" if not math.isfinite(observed) else "no_matches"),
        })
    return rows


def segment_hits_sphere(a, b, center, radius):
    """Exact closest-point test for a line segment and a spherical mask."""
    ab = [y - x for x, y in zip(a, b)]
    ac = [y - x for x, y in zip(a, center)]
    denom = sum(v * v for v in ab)
    t = max(0.0, min(1.0, sum(x*y for x, y in zip(ab, ac)) / denom)) if denom else 0.0
    closest = [x + t*v for x, v in zip(a, ab)]
    return math.dist(closest, center) <= radius


def lesion_edge_burden(streamlines, center, radius):
    """Estimate toy edge-wise weighted streamline intersection fractions.

    Input records: (node_a, node_b, positive_weight, polyline_xyz).
    Each intersected streamline is counted once, even if multiple segments hit.
    This is geometric overlap, not an estimate of biological disconnection.
    """
    if len(center) != 3 or not all(map(math.isfinite, center)) or not math.isfinite(radius) or radius < 0:
        raise ValueError("invalid spherical lesion")
    totals = {}
    for a, b, weight, points in streamlines:
        if (a == b or not math.isfinite(weight) or weight <= 0 or len(points) < 2
                or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in points)):
            raise ValueError("invalid streamline")
        key = tuple(sorted((a, b)))
        hit = any(segment_hits_sphere(x, y, center, radius)
                  for x, y in zip(points[:-1], points[1:]))
        total, affected = totals.get(key, (0.0, 0.0))
        totals[key] = (total + weight, affected + weight * hit)
    return [{"edge": list(key), "total_weight": total, "intersected_weight": affected,
             "intersection_fraction": affected / total}
            for key, (total, affected) in sorted(totals.items())]


def synthetic_example():
    """Create a 5 x 5 toy spatial graph and synthetic polylines."""
    coords = [(float(x), float(y), 0.0) for y in range(5) for x in range(5)]
    n = len(coords)
    weights = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            if math.dist(coords[i], coords[j]) == 1.0:
                weights[i][j] = weights[j][i] = 1.0
    # Deliberate nonlocal shortcut: topology need not follow spatial distance.
    weights[12][19] = weights[19][12] = 4.0
    streamlines = [
        (0, 1, 2.0, [(-2., 0., 0.), (2., 0., 0.)]),
        (1, 0, 1.0, [(-2., 2., 0.), (2., 2., 0.)]),
        (1, 2, 1.0, [(-2., 3., 0.), (2., 3., 0.)]),
    ]
    return {
        "data": "fully synthetic educational example",
        "distance_analysis": geometry_matched_distance(coords, weights, [12], [19, 14], 0.5),
        "lesion_edge_burden": lesion_edge_burden(streamlines, (0., 0., 0.), 0.75),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(synthetic_example(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
