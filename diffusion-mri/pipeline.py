"""DTI, deterministic principal-direction tracking and endpoint connectivity.

AI-assisted educational software; default inputs are a synthetic diffusion phantom.
Not a clinical or validated whole-brain tractography pipeline.
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.dti import TensorModel
from scipy.sparse.csgraph import shortest_path


def phantom(folder):
    """Write a noise-free single-fiber DWI phantom and matching NIfTI masks."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(32, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    bvecs = np.vstack(([0.,0.,0.], dirs))
    bvals = np.r_[0., np.full(len(dirs), 1000.)]
    tensor = np.diag([.0015, .0003, .0003])
    signal = 1000 * np.exp(-bvals * np.einsum("ni,ij,nj->n", bvecs, tensor, bvecs))
    shape = (14,7,7)
    mask = np.zeros(shape, bool)
    mask[1:13,2:5,2:5] = True
    seeds = np.zeros(shape, bool)
    seeds[6,2:5,2:5] = True
    labels = np.zeros(shape, np.int16)
    labels[1:3] = mask[1:3]
    labels[11:13] = mask[11:13] * 2
    dwi = np.zeros(shape+(len(bvals),), np.float32)
    dwi[mask] = signal
    affine = np.diag([2.,2.,2.,1.])
    for name, data in (("dwi",dwi),("mask",mask.astype(np.uint8)),
                       ("seeds",seeds.astype(np.uint8)),("labels",labels)):
        nib.save(nib.Nifti1Image(data,affine),folder/f"{name}.nii.gz")
    np.savetxt(folder/"dwi.bval",bvals[None,:],fmt="%.8f")
    np.savetxt(folder/"dwi.bvec",bvecs.T,fmt="%.10f")
    return folder


def load_inputs(dwi_path, bval_path, bvec_path, mask_path, seeds_path, labels_path):
    """Require prealigned grids, positive diagonal spatial affine, FSL-format bvecs.

    Gradients must already correspond to voxel axes. No rotation, resampling,
    motion correction or distortion correction is performed.
    """
    img = nib.load(str(dwi_path))
    dwi = img.get_fdata(dtype=np.float32)
    affine = img.affine
    basis = affine[:3,:3]
    if (dwi.ndim != 4 or not np.isfinite(dwi).all() or (dwi<0).any()
            or not np.isfinite(affine).all()
            or not np.allclose(basis,np.diag(np.diag(basis)),atol=1e-6)
            or (np.diag(basis)<=0).any()):
        raise ValueError("require finite nonnegative 4D DWI and positive axis-aligned grid")
    arrays = []
    for path in (mask_path,seeds_path,labels_path):
        other = nib.load(str(path))
        a = other.get_fdata()
        if a.shape != dwi.shape[:3] or not np.allclose(other.affine,affine,atol=1e-5,rtol=0):
            raise ValueError("input grids do not match")
        if not np.isfinite(a).all() or (a<0).any() or not np.equal(a,np.floor(a)).all():
            raise ValueError("expected nonnegative integer mask/labels")
        arrays.append(a)
    mask,seeds,labels = arrays
    if not np.isin(mask,[0,1]).all() or not np.isin(seeds,[0,1]).all():
        raise ValueError("mask and seeds must be binary")
    mask,seeds = mask.astype(bool),seeds.astype(bool)
    if not mask.any() or not seeds.any() or (seeds & ~mask).any():
        raise ValueError("invalid tracking/seed masks")
    if labels.max()>np.iinfo(np.int32).max:
        raise ValueError("label ID exceeds int32")
    bvals = np.loadtxt(bval_path).reshape(-1)
    bvecs = np.loadtxt(bvec_path)
    if bvecs.shape != (3,len(bvals)) or len(bvals)!=dwi.shape[-1]:
        raise ValueError("gradient dimensions mismatch")
    bvecs = bvecs.T.copy()
    if not np.isfinite(bvals).all() or (bvals<0).any() or not np.isfinite(bvecs).all():
        raise ValueError("invalid gradient values")
    b0 = bvals<=50
    norms = np.linalg.norm(bvecs[~b0],axis=1)
    if not b0.any() or len(norms)<6 or not np.allclose(norms,1,atol=.01):
        raise ValueError("need b0 and at least six unit diffusion directions")
    g = bvecs[~b0]
    design = np.column_stack([g[:,0]**2,g[:,1]**2,g[:,2]**2,
                              2*g[:,0]*g[:,1],2*g[:,0]*g[:,2],2*g[:,1]*g[:,2]])
    if np.linalg.matrix_rank(design)<6:
        raise ValueError("rank-deficient diffusion gradient design")
    if np.ptp(bvals[~b0])>100:
        raise ValueError("educational tensor pipeline requires one nonzero shell")
    if (dwi[mask][:,b0].mean(axis=1)<=0).any():
        raise ValueError("nonpositive baseline signal inside tracking mask")
    bvecs[b0]=0
    bvecs[~b0]/=norms[:,None]
    return dwi,affine,mask,seeds,labels.astype(np.int32),bvals,bvecs


def tensor_maps(dwi,bvals,bvecs,mask):
    gtab = gradient_table(bvals,bvecs=bvecs,b0_threshold=50)
    fit = TensorModel(gtab,fit_method="WLS").fit(dwi,mask=mask)
    fa = np.nan_to_num(fit.fa,nan=0.,posinf=0.,neginf=0.)
    md = np.nan_to_num(fit.md,nan=0.,posinf=0.,neginf=0.)
    return fa,md,fit.evecs[...,0]


def nearest_index(point, shape):
    idx = np.floor(np.asarray(point)+.5).astype(int)
    return tuple(idx) if np.all((idx>=0)&(idx<shape)) else None


def deterministic_tracks(directions,mask,seeds,spacing,step_mm=1.,max_steps=200,max_angle=45):
    """Nearest-neighbor integration of the fitted principal tensor direction.

    Directions are axial; signs are aligned with the preceding direction.
    Tracks terminate before leaving mask or exceeding angular threshold.
    This deliberately simple tracker is not DIPY's production tracker.
    """
    if not np.isfinite(step_mm) or step_mm<=0 or max_steps<1 or not 0<=max_angle<=90:
        raise ValueError("invalid tracking parameters")
    spacing=np.asarray(spacing,float)
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or (spacing<=0).any():
        raise ValueError("invalid voxel spacing")
    if step_mm>float(spacing.min()):
        raise ValueError("step must not exceed smallest voxel spacing")
    cos_limit=np.cos(np.deg2rad(max_angle))
    def half(start,sign):
        p=start.astype(float)
        idx=tuple(start)
        previous=sign*directions[idx]
        points=[p.copy()]
        for _ in range(max_steps):
            idx=nearest_index(p,mask.shape)
            if idx is None or not mask[idx]:
                break
            direction=np.asarray(directions[idx],float).copy()
            norm=np.linalg.norm(direction)
            if not np.isfinite(norm) or norm<1e-8:
                break
            direction/=norm
            if np.dot(direction,previous)<0:
                direction=-direction
            if np.dot(direction,previous)<cos_limit:
                break
            q=p+step_mm*direction/spacing
            qidx=nearest_index(q,mask.shape)
            if qidx is None or not mask[qidx]:
                break
            points.append(q.copy())
            p,previous=q,direction
        return points
    result=[]
    for start in np.argwhere(seeds & mask):
        points=np.asarray(half(start,-1)[::-1]+half(start,1)[1:])
        if len(points)>=2:
            result.append(points)
    return result


def endpoint_matrix(tracks,labels):
    """Count undirected inter-label streamlines; preserve original label IDs."""
    ids=np.unique(labels[labels>0])
    index={int(v):i for i,v in enumerate(ids)}
    matrix=np.zeros((len(ids),len(ids)),np.int64)
    rejected={"outside":0,"unlabeled":0,"same_label":0}
    for tr in tracks:
        a,b=nearest_index(tr[0],labels.shape),nearest_index(tr[-1],labels.shape)
        if a is None or b is None:
            rejected["outside"]+=1
            continue
        i,j=int(labels[a]),int(labels[b])
        if not i or not j:
            rejected["unlabeled"]+=1
        elif i==j:
            rejected["same_label"]+=1
        else:
            matrix[index[i],index[j]]+=1
            matrix[index[j],index[i]]+=1
    return ids,matrix,rejected


def graph_summary(matrix):
    w=np.asarray(matrix,float)
    if w.ndim!=2 or w.shape[0]!=w.shape[1] or not np.isfinite(w).all() or (w<0).any() or not np.allclose(w,w.T) or np.any(np.diag(w)):
        raise ValueError("invalid adjacency matrix")
    n=len(w)
    costs=np.divide(1.,w,out=np.zeros_like(w),where=w>0)
    dist=shortest_path(costs,directed=False) if n else costs
    inv=np.divide(1.,dist,out=np.zeros_like(dist),where=np.isfinite(dist)&(dist>0))
    return {"nodes":n,"edges":int(np.count_nonzero(np.triu(w,1))),
            "degree":np.count_nonzero(w,axis=1).tolist(),"strength":w.sum(axis=1).tolist(),
            "global_efficiency":float(inv.sum()/(n*(n-1))) if n>1 else None}


def run(paths,output,fa_threshold=.15,source="external local inputs"):
    if not 0<=fa_threshold<=1:
        raise ValueError("FA threshold must be in [0,1]")
    dwi,affine,mask,seeds,labels,bvals,bvecs=load_inputs(*paths)
    fa,md,directions=tensor_maps(dwi,bvals,bvecs,mask)
    tracking_mask=mask & (fa>=fa_threshold)
    tracks=deterministic_tracks(directions,tracking_mask,seeds,np.diag(affine)[:3],
                                step_mm=min(1.,float(np.diag(affine)[:3].min())))
    ids,matrix,rejected=endpoint_matrix(tracks,labels)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    for name,data in (("fa",fa),("md",md)):
        nib.save(nib.Nifti1Image(data.astype(np.float32),affine),output/f"{name}.nii.gz")
    world=[nib.affines.apply_affine(affine,t) for t in tracks]
    tractogram=nib.streamlines.Tractogram(world,affine_to_rasmm=np.eye(4))
    nib.streamlines.save(tractogram,str(output/"tracks.tck"))
    np.savetxt(output/"connectivity.csv",matrix,fmt="%d",delimiter=",")
    np.savetxt(output/"label_ids.csv",ids,fmt="%d")
    qc={"source":source,"shape":list(dwi.shape),"fa_threshold":fa_threshold,
        "mean_fa":float(fa[mask].mean()),"mean_md_mm2_s":float(md[mask].mean()),
        "seed_voxels":int(seeds.sum()),"tracked_streamlines":len(tracks),
        "assigned_streamlines":int(matrix.sum()//2),"rejected_endpoints":rejected,
        "graph":graph_summary(matrix)}
    (output/"qc.json").write_text(json.dumps(qc,indent=2,allow_nan=False)+"\n")
    return qc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("outputs"))
    p.add_argument("--inputs",nargs=6,metavar=("DWI","BVAL","BVEC","MASK","SEEDS","LABELS"))
    args=p.parse_args()
    if args.inputs:
        paths=args.inputs; source="external local inputs"
    else:
        folder=phantom(args.output/"phantom")
        paths=[folder/x for x in ("dwi.nii.gz","dwi.bval","dwi.bvec","mask.nii.gz","seeds.nii.gz","labels.nii.gz")]
        source="synthetic single-fiber phantom"
    print(json.dumps(run(paths,args.output,source=source),indent=2))


if __name__=="__main__":
    main()
