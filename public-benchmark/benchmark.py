"""Version-checked public anatomical MRI test-retest quality-control benchmark.

AI-assisted code; actual public source is OpenNeuro ds000114 v1.0.2.
Raw images stay local. This is image-I/O and resampling QC, not clinical validation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen, Request

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np


DATASET="ds000114"
VERSION="1.0.2"
DOI="10.18112/openneuro.ds000114.v1.0.2"
REPO="https://github.com/OpenNeuroDatasets/ds000114.git"
BASE="https://s3.amazonaws.com/openneuro.org/ds000114"
FILES={s:f"sub-01/ses-{s}/anat/sub-01_ses-{s}_T1w.nii.gz" for s in ("test","retest")}


def git_read(repo,path):
    return subprocess.run(["git","-C",str(repo),"show",f"HEAD:{path}"],
                          check=True,capture_output=True,text=True).stdout


def annex_key(pointer):
    """Extract expected byte count and checksum from pinned git-annex pointer."""
    match=re.search(r"(MD5E?|SHA256E?)-s(\d+)--([a-fA-F0-9]{32,64})(?:\.|/|$)",pointer)
    if match is None:
        raise ValueError("unsupported or missing git-annex key; do not use unverified data")
    backend,size,digest=match.groups()
    algo="sha256" if backend.startswith("SHA256") else "md5"
    if len(digest)!=(64 if algo=="sha256" else 32):
        raise ValueError("invalid git-annex digest")
    return int(size),algo,digest.lower()


def verify(path,key):
    size,algo,expected=key
    h=hashlib.new(algo);sha=hashlib.sha256()
    count=0
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk);sha.update(chunk);count+=len(chunk)
    if count!=size or h.hexdigest()!=expected:
        raise ValueError("download does not match the version-pinned annex key")
    return {"bytes":count,"sha256":sha.hexdigest(),"annex_digest":expected,"annex_algorithm":algo}


def download(url,dest,key):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        return verify(dest,key)
    tmp=dest.with_name(dest.name+".partial")
    try:
        with urlopen(Request(url,headers={"User-Agent":"Research-portfolio-QC/1.0"}),timeout=90) as response,tmp.open("wb") as f:
            total=0
            while True:
                chunk=response.read(1024*1024)
                if not chunk:break
                total+=len(chunk)
                if total>key[0]:
                    raise ValueError("download exceeds pinned byte count")
                f.write(chunk)
        record=verify(tmp,key)
        tmp.replace(dest)
        return record
    finally:
        tmp.unlink(missing_ok=True)


def public_inputs(cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    metadata=cache/"metadata"
    if not metadata.exists():
        subprocess.run(["git","clone","--depth","1","--branch",VERSION,REPO,str(metadata)],check=True)
    head=subprocess.run(["git","-C",str(metadata),"rev-parse","HEAD"],check=True,capture_output=True,text=True).stdout.strip()
    pinned=subprocess.run(["git","-C",str(metadata),"rev-parse",f"refs/tags/{VERSION}^{{commit}}"],
                          check=True,capture_output=True,text=True).stdout.strip()
    if head!=pinned:
        raise ValueError("cached metadata checkout is not requested version")
    desc=json.loads(git_read(metadata,"dataset_description.json"))
    if desc.get("License")!="CC0" or desc.get("DatasetDOI","").removeprefix("doi:")!=DOI:
        raise ValueError("dataset license or DOI differs from expected metadata")
    paths=[];manifest=[]
    for session,relative in FILES.items():
        key=annex_key(git_read(metadata,relative))
        path=cache/f"{session}.nii.gz"
        source=f"{BASE}/{relative}"
        info=download(source,path,key)
        paths.append(path)
        manifest.append({"session":session,"source":source,"bids_path":relative,**info})
    return paths,{"dataset":DATASET,"version":VERSION,"doi":DOI,"license":"CC0",
                  "metadata_commit":head,"files":manifest}


def canonical_image(path):
    img=nib.as_closest_canonical(nib.load(str(path)))
    a=img.get_fdata(dtype=np.float32)
    if a.ndim!=3 or not np.isfinite(a).all() or not np.isfinite(img.affine).all() or abs(np.linalg.det(img.affine[:3,:3]))<1e-10:
        raise ValueError("expected finite 3D image and valid affine")
    return img,a


def summary(img,a):
    positive=a[a>0]
    if len(positive)==0:
        raise ValueError("no positive voxels")
    p=np.percentile(positive,[5,50,95])
    return {"shape":list(a.shape),"orientation":list(nib.aff2axcodes(img.affine)),
            "voxel_spacing_mm":nib.affines.voxel_sizes(img.affine).tolist(),
            "positive_voxel_fraction":float((a>0).mean()),
            "positive_intensity_percentiles_5_50_95":p.tolist()}


def roundtrip(img,a):
    """Downsample then interpolate back, quantifying numerical—not biological—error."""
    scale=np.diag([2.,2.,2.,1.])
    shape=tuple((np.asarray(a.shape)+1)//2)
    coarse=resample_from_to(img,(shape,img.affine@scale),order=1)
    fine=resample_from_to(coarse,(a.shape,img.affine),order=1).get_fdata(dtype=np.float32)
    # Avoid extrapolation at the last plane when dimensions are even.
    valid=np.ones(a.shape,bool)
    for axis,length in enumerate(a.shape):
        if length%2==0:
            index=[slice(None)]*3;index[axis]=-1;valid[tuple(index)]=False
    valid &= a>0
    if not valid.any():
        raise ValueError("no positive supported voxels")
    x=a[valid].astype(float);y=fine[valid].astype(float)
    denom=np.sqrt(np.mean(x*x))
    return {"supported_positive_voxels":int(valid.sum()),
            "normalized_rmse":float(np.sqrt(np.mean((x-y)**2))/denom)}


def benchmark(paths,provenance):
    rows=[]
    for session,path in zip(("test","retest"),paths):
        img,a=canonical_image(path)
        rows.append({"session":session,"qc":summary(img,a),"resampling":roundtrip(img,a)})
    return {"provenance":provenance,"sessions":rows,
            "interpretation":"Separate-session image QC; no registration, segmentation, test-retest reliability or clinical inference."}


def synthetic_fixture(cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    xyz=np.indices((13,15,11)).astype(float)
    a=100+xyz[0]+2*xyz[1]+3*xyz[2]
    paths=[]
    for session,array in (("test",a),("retest",a*1.1)):
        path=cache/f"{session}.nii.gz"
        nib.save(nib.Nifti1Image(array.astype(np.float32),np.diag([1.2,1.2,1.5,1.])),path)
        paths.append(path)
    return paths,{"dataset":"synthetic linear intensity fixture","license":"not external data"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public",action="store_true",help="Download and verify public dataset files")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--output",type=Path,default=Path("outputs/benchmark.json"))
    a=p.parse_args()
    paths,provenance=public_inputs(a.cache/"public") if a.public else synthetic_fixture(a.cache/"synthetic")
    result=benchmark(paths,provenance)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
