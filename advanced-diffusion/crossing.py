"""Single-shell CSD and seeded probabilistic tracking on a crossing-fiber phantom.

AI-assisted educational implementation. Known response, synthetic data only.
The tracker samples a discretized FOD; it is not a production DIPY/iFOD2 tracker.
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.data import get_sphere
from dipy.direction.peaks import peak_directions
from dipy.reconst.csdeconv import ConstrainedSphericalDeconvModel
from dipy.reconst.dti import TensorModel


def phantom(seed=42):
    rng=np.random.default_rng(seed)
    directions=rng.normal(size=(96,3))
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    bvecs=np.vstack((np.zeros((3,3)),directions))
    bvals=np.r_[np.zeros(3),np.full(96,2000.)]
    response=np.array([.0017,.0003,.0003])
    def signal(axis):
        tensor=np.eye(3)*response[1]+(response[0]-response[1])*np.outer(axis,axis)
        return 1000*np.exp(-bvals*np.einsum("ni,ij,nj->n",bvecs,tensor,bvecs))
    sx,sy=signal([1,0,0]),signal([0,1,0])
    signals=np.stack([sx,sy,(sx+sy)/2])
    tissue=np.zeros((15,15,5),np.uint8)
    tissue[1:14,6:9,1:4]=1
    tissue[6:9,1:14,1:4]=2
    tissue[6:9,6:9,1:4]=3
    labels=np.zeros_like(tissue)
    labels[1:3,:,:]=(tissue[1:3,:,:]>0)*1
    labels[12:14,:,:]=(tissue[12:14,:,:]>0)*2
    labels[:,1:3,:]=(tissue[:,1:3,:]>0)*3
    labels[:,12:14,:]=(tissue[:,12:14,:]>0)*4
    return signals,bvals,bvecs,response,tissue,labels


def reconstruct(signals,bvals,bvecs,response):
    """Fit known-response single-shell CSD and DTI to three distinct signals."""
    gtab=gradient_table(bvals,bvecs=bvecs,b0_threshold=50)
    sphere=get_sphere(name="symmetric724")
    model=ConstrainedSphericalDeconvModel(gtab,(response,1000.),sh_order_max=8)
    fit=model.fit(signals)
    fod=np.maximum(np.asarray(fit.odf(sphere),float),0)
    tensor=TensorModel(gtab,fit_method="WLS").fit(signals)
    peaks=[]
    for row in fod:
        dirs,values,_=peak_directions(row,sphere,relative_peak_threshold=.35,min_separation_angle=35)
        peaks.append({"directions":dirs.tolist(),"values":values.tolist()})
    return sphere.vertices,fod,peaks,np.asarray(tensor.fa),np.asarray(tensor.evecs[...,0])


def nearest(point,shape):
    i=np.floor(np.asarray(point)+.5).astype(int)
    return tuple(i) if np.all((i>=0)&(i<shape)) else None


def sample_direction(vertices,amplitudes,rng,previous=None,max_angle=35.,relative_floor=.15):
    """Sample nonnegative FOD amplitudes on a fixed symmetric sphere.

    Discrete samples are proportional to amplitudes, not calibrated posterior
    fiber probabilities. Forward angular constraint resolves antipodal sign.
    """
    v=np.asarray(vertices,float)
    p=np.asarray(amplitudes,float).copy()
    if (v.ndim!=2 or v.shape[1]!=3 or p.shape!=(len(v),)
            or not np.isfinite(v).all() or not np.isfinite(p).all() or (p<0).any()
            or not 0<=relative_floor<=1 or not 0<max_angle<=90):
        raise ValueError("invalid direction distribution")
    if not len(p) or p.max()<=0:
        return None
    p[p<relative_floor*p.max()]=0
    if previous is not None:
        prev=np.asarray(previous,float)
        norm=np.linalg.norm(prev)
        if prev.shape!=(3,) or not np.isfinite(norm) or norm==0:
            raise ValueError("invalid previous direction")
        p[(v @ (prev/norm))<np.cos(np.deg2rad(max_angle))]=0
    total=p.sum()
    return v[rng.choice(len(v),p=p/total)] if total>0 else None


def track(tissue,vertices,fod,n_tracks=160,seed=42,step=.35,max_steps=80):
    """Bidirectional nearest-neighbor integration in unit voxel coordinates."""
    if not isinstance(n_tracks,int) or n_tracks<1 or not isinstance(max_steps,int) or max_steps<1 or not 0<step<=1:
        raise ValueError("invalid tracking parameters")
    rng=np.random.default_rng(seed)
    seeds=np.argwhere(tissue==3)
    if not len(seeds):
        raise ValueError("no crossing seed voxels")
    tracks=[]
    for _ in range(n_tracks):
        start=seeds[rng.integers(len(seeds))].astype(float)
        initial=sample_direction(vertices,fod[2],rng)
        if initial is None:
            continue
        def half(direction):
            p=start.copy()
            points=[p.copy()]
            for _ in range(max_steps):
                q=p+step*direction
                i=nearest(q,tissue.shape)
                if i is None or tissue[i]==0:
                    break
                points.append(q.copy())
                p=q
                direction=sample_direction(vertices,fod[int(tissue[i])-1],rng,direction)
                if direction is None:
                    break
            return points
        points=np.asarray(half(-initial)[::-1]+half(initial)[1:])
        if len(points)>1:
            tracks.append(points)
    return tracks


def endpoint_counts(tracks,labels):
    matrix=np.zeros((4,4),int)
    rejected=0
    for points in tracks:
        a,b=nearest(points[0],labels.shape),nearest(points[-1],labels.shape)
        i,j=(int(labels[a]) if a is not None else 0,int(labels[b]) if b is not None else 0)
        if i==0 or j==0 or i==j:
            rejected+=1
        else:
            matrix[i-1,j-1]+=1
            matrix[j-1,i-1]+=1
    return matrix,rejected


def run(output,n_tracks=160,seed=42):
    signals,bvals,bvecs,response,tissue,labels=phantom()
    vertices,fod,peaks,fa,tensor_dirs=reconstruct(signals,bvals,bvecs,response)
    tracks=track(tissue,vertices,fod,n_tracks=n_tracks,seed=seed)
    matrix,rejected=endpoint_counts(tracks,labels)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    affine=np.eye(4)
    dwi=np.zeros(tissue.shape+(len(bvals),),np.float32)
    for i in range(1,4):
        dwi[tissue==i]=signals[i-1]
    for name,data in (("dwi",dwi),("tissue",tissue),("labels",labels)):
        nib.save(nib.Nifti1Image(data,affine),output/f"{name}.nii.gz")
    np.savetxt(output/"dwi.bval",bvals[None,:])
    np.savetxt(output/"dwi.bvec",bvecs.T)
    np.savez_compressed(output/"fod_samples.npz",vertices=vertices,fod=fod,fa=fa,tensor_dirs=tensor_dirs)
    nib.streamlines.save(nib.streamlines.Tractogram(tracks,affine_to_rasmm=affine),str(output/"tracks.tck"))
    np.savetxt(output/"connectivity.csv",matrix,fmt="%d",delimiter=",")
    result={"data":"synthetic crossing-fiber phantom","seed":seed,"requested_tracks":n_tracks,
            "generated_tracks":len(tracks),"assigned_tracks":int(matrix.sum()//2),"rejected_tracks":rejected,
            "label_order":["left","right","inferior","superior"],
            "crossing_peak_count":len(peaks[2]["directions"]),"peaks":peaks,"tensor_fa":fa.tolist(),
            "expected_axis_pairs_count":int(matrix[0,1]+matrix[2,3]),
            "other_assigned_pair_count":int(matrix.sum()//2-matrix[0,1]-matrix[2,3])}
    (output/"qc.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("outputs"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--tracks",type=int,default=160)
    args=p.parse_args()
    print(json.dumps(run(args.output,args.tracks,args.seed),indent=2))
