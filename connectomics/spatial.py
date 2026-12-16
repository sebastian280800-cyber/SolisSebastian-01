"""Synthetic longitudinal imaging, spatial escape, and grid QC.

AI-assisted portfolio demonstration; no clinical data or clinical validation.
Assumes already aligned, orthogonal voxel grids with known spacing in mm.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


def mask_on_grid(mask, affine, reference_shape, reference_affine, atol=1e-5):
    """Reject invalid binary masks and mismatched physical grids; do not register."""
    m = np.asarray(mask)
    a, r = np.asarray(affine, float), np.asarray(reference_affine, float)
    if m.ndim != 3 or m.shape != tuple(reference_shape):
        raise ValueError("mask shape mismatch")
    for matrix in (a, r):
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1])
                or abs(np.linalg.det(matrix[:3, :3])) < 1e-12):
            raise ValueError("invalid affine")
    if not np.allclose(a, r, atol=atol, rtol=0):
        raise ValueError("mask affine mismatch")
    if not np.isin(m, [0, 1]).all():
        raise ValueError("mask must be binary")
    basis = r[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    unit = basis / spacing
    if not np.allclose(unit.T @ unit, np.eye(3), atol=1e-6):
        raise ValueError("sheared grid unsupported")
    return m.astype(bool), spacing


def spatial_evolution(baseline, followup, baseline_affine, followup_affine,
                      thresholds_mm=(0, 5, 10)):
    """Partition lesion masks and summarize new territory by distance to baseline."""
    b, spacing = mask_on_grid(baseline, baseline_affine, np.shape(baseline), baseline_affine)
    f, _ = mask_on_grid(followup, followup_affine, b.shape, baseline_affine)
    if not b.any():
        raise ValueError("baseline mask is empty")
    thresholds = [float(t) for t in thresholds_mm]
    if not all(np.isfinite(t) and t >= 0 for t in thresholds):
        raise ValueError("distance thresholds must be finite and nonnegative")
    new, persistent, resolved = f & ~b, f & b, b & ~f
    distances = distance_transform_edt(~b, sampling=spacing)[new]
    voxel_ml = float(np.prod(spacing) / 1000)
    counts = {name: int(m.sum()) for name, m in
              [("baseline", b), ("followup", f), ("new", new),
               ("persistent", persistent), ("resolved", resolved)]}
    shift = None
    if f.any():
        shift = float(np.linalg.norm((np.argwhere(f).mean(0) - np.argwhere(b).mean(0)) * spacing))
    return {
        "voxel_counts": counts,
        "volumes_ml": {k: v * voxel_ml for k, v in counts.items()},
        "dice": 2 * counts["persistent"] / (counts["baseline"] + counts["followup"]),
        "centroid_shift_mm": shift,
        "median_new_voxel_distance_mm": float(np.median(distances)) if distances.size else None,
        "distance_sensitivity": [{"threshold_mm": t, "new_voxels_beyond": int((distances > t).sum()),
                                 "fraction_of_new": float((distances > t).mean()) if distances.size else None}
                                for t in thresholds],
    }


def dose_escape(baseline, followup, dose, baseline_affine, followup_affine, dose_affine,
                thresholds_gy=(10, 30, 50)):
    """Report fractions of newly involved voxels below arbitrary synthetic dose levels."""
    b, _ = mask_on_grid(baseline, baseline_affine, np.shape(baseline), baseline_affine)
    f, _ = mask_on_grid(followup, followup_affine, b.shape, baseline_affine)
    d = np.asarray(dose, float)
    mask_on_grid(np.zeros(d.shape, dtype=bool), dose_affine, b.shape, baseline_affine)
    if not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("invalid dose")
    if not b.any():
        raise ValueError("empty baseline")
    values = d[f & ~b]
    thresholds = [float(t) for t in thresholds_gy]
    if not all(np.isfinite(t) and t >= 0 for t in thresholds):
        raise ValueError("invalid threshold")
    return [{"threshold_gy": t, "new_voxels_below": int((values < t).sum()),
             "fraction_of_new": float((values < t).mean()) if values.size else None}
            for t in thresholds]


def synthetic_example():
    grid = np.indices((40, 40, 40))
    b = ((grid - np.array([16, 20, 20])[:, None, None, None]) ** 2).sum(0) <= 25
    f = ((grid - np.array([21, 20, 20])[:, None, None, None]) ** 2).sum(0) <= 49
    dose = 60 * np.exp(-((grid - np.array([16, 20, 20])[:, None, None, None]) ** 2).sum(0) / 100)
    affine = np.diag([2., 2., 2., 1.])
    return {"data": "synthetic aligned masks and toy dose field",
            "evolution": spatial_evolution(b, f, affine, affine),
            "dose_escape": dose_escape(b, f, dose, affine, affine, affine)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/spatial.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(synthetic_example(), indent=2, allow_nan=False) + "\n")
