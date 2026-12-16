"""Integrated synthetic longitudinal imaging-to-network example.

AI-assisted educational implementation, not a reproduction of any unpublished
study. All regions, masks, graph weights and results are artificial.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist


def region_fingerprint(mask, atlas, ids):
    """Normalized voxel occupancy across regions; NOT disconnectivity/ChaCo."""
    mask, atlas = np.asarray(mask), np.asarray(atlas)
    ids = np.asarray(ids)
    if (mask.shape != atlas.shape or mask.ndim != 3 or not np.isin(mask,[0,1]).all()
            or ids.ndim != 1 or len(ids)==0 or len(np.unique(ids))!=len(ids) or (ids<=0).any()
            or not np.isfinite(atlas).all() or (atlas<0).any()
            or not np.equal(atlas,np.floor(atlas)).all()):
        raise ValueError("invalid mask, atlas or region IDs")
    selected=atlas[mask.astype(bool)]
    counts=np.array([(selected==i).sum() for i in ids],float)
    if len(selected)==0:
        return None
    if counts.sum()!=len(selected):
        raise ValueError("mask contains unmapped voxels")
    return counts/counts.sum()


def distances(weights):
    w=np.asarray(weights,float)
    if (w.ndim!=2 or w.shape[0]!=w.shape[1] or len(w)==0
            or not np.isfinite(w).all() or (w<0).any()
            or not np.allclose(w,w.T,rtol=0,atol=1e-12) or np.any(np.diag(w))):
        raise ValueError("expected symmetric nonnegative weighted adjacency")
    w=(w+w.T)/2
    cost=np.divide(1.,w,out=np.zeros_like(w),where=w>0)
    return shortest_path(cost,directed=False)


def matched_contrast(source,target,coordinates,weights,tolerance=1.0):
    """Weighted region-level contrast with explicitly reported matching coverage.

    Euclidean reference: expected distance from a candidate to source regions.
    Network reference: expected shortest-path cost from source regions.
    Controls exclude source- and target-occupied regions. Targets with no
    geometrically matched controls or infinite source distances are excluded
    and their mass reported. This descriptive estimator is not a patient-level
    inference method or a published study implementation.
    """
    p,q=np.asarray(source,float),np.asarray(target,float)
    coords=np.asarray(coordinates,float)
    if (p.ndim!=1 or q.shape!=p.shape or coords.shape!=(len(p),3)
            or not np.isfinite(coords).all() or not np.isfinite(p).all()
            or not np.isfinite(q).all() or (p<0).any() or (q<0).any()
            or not np.isclose(p.sum(),1) or not np.isclose(q.sum(),1)
            or not np.isfinite(tolerance) or tolerance<0):
        raise ValueError("invalid fingerprint, geometry or tolerance")
    d=distances(weights)
    if d.shape!=(len(p),len(p)):
        raise ValueError("graph size mismatch")
    active=p>0
    euclidean=p[active] @ cdist(coords[active],coords)
    network=p[active] @ d[active,:]
    controls=(p==0)&(q==0)&np.isfinite(network)
    matched=[]
    for j in np.flatnonzero(q):
        pool=np.flatnonzero(controls & (abs(euclidean-euclidean[j])<=tolerance))
        if len(pool) and np.isfinite(network[j]):
            matched.append({"region_index":int(j),"mass":float(q[j]),
                            "euclidean_mm":float(euclidean[j]),
                            "observed_cost":float(network[j]),
                            "expected_cost":float(network[pool].mean()),
                            "control_indices":pool.tolist()})
    coverage=sum(r["mass"] for r in matched)
    observed=sum(r["mass"]*r["observed_cost"] for r in matched)/coverage if coverage else None
    expected=sum(r["mass"]*r["expected_cost"] for r in matched)/coverage if coverage else None
    return {"matched_target_mass":coverage,"unmatched_target_mass":max(0.,1-coverage),
            "observed_cost":observed,"matched_control_cost":expected,
            "expected_minus_observed":expected-observed if coverage else None,
            "matched_regions":matched}


def analyze(baseline,followup,atlas,ids,coords,weights,spacing=(1.,1.,1.),
            thresholds=(0.,2.,4.),tolerance=2.):
    b,f=np.asarray(baseline),np.asarray(followup)
    spacing=np.asarray(spacing,float)
    if (b.shape!=f.shape or b.shape!=np.shape(atlas) or b.ndim!=3
            or not np.isin(b,[0,1]).all() or not np.isin(f,[0,1]).all()
            or not b.any() or spacing.shape!=(3,) or not np.isfinite(spacing).all()
            or (spacing<=0).any()):
        raise ValueError("invalid aligned masks or spacing")
    b,f=b.astype(bool),f.astype(bool)
    source=region_fingerprint(b,atlas,ids)
    distance=distance_transform_edt(~b,sampling=spacing)
    rows=[]
    for t in thresholds:
        if not np.isfinite(t) or t<0:
            raise ValueError("invalid sensitivity threshold")
        novel=f & ~b & (distance>t)
        target=region_fingerprint(novel,atlas,ids)
        rows.append({"threshold_mm":float(t),"novel_voxels":int(novel.sum()),
                     "contrast":matched_contrast(source,target,coords,weights,tolerance)
                     if target is not None else None})
    return rows


def example():
    # Twenty-five artificial parcels tiled on a 15 x 15 x 3 grid.
    ids=np.arange(1,26)
    atlas=np.repeat(np.repeat(ids.reshape(5,5),3,0),3,1)
    atlas=np.repeat(atlas[...,None],3,axis=2)
    coords=np.array([(3*i+1,3*j+1,1.) for i in range(5) for j in range(5)])
    w=(np.isclose(cdist(coords,coords),3.)).astype(float)
    w[12,19]=w[19,12]=4.
    b=atlas==13
    f=b|(atlas==20)|(atlas==15)
    return {"data":"synthetic parcel occupancy, not lesion disconnectivity",
            "sensitivity":analyze(b,f,atlas,ids,coords,w)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("outputs/longitudinal.json"))
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(example(),indent=2,allow_nan=False)+"\n")
