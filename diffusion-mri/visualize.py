"""Generate synthetic diffusion QC and three-dimensional streamline views."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def figures(folder):
    folder=Path(folder)
    out=folder/"figures";out.mkdir(exist_ok=True)
    fa=nib.load(str(folder/"fa.nii.gz")).get_fdata()
    md=nib.load(str(folder/"md.nii.gz")).get_fdata()
    tracks=nib.streamlines.load(str(folder/"tracks.tck")).streamlines
    w=np.loadtxt(folder/"connectivity.csv",delimiter=",",ndmin=2)
    ids=np.loadtxt(folder/"label_ids.csv",dtype=int,ndmin=1)
    fig=plt.figure(figsize=(10,7),layout="constrained")
    ax=fig.add_subplot(221)
    im=ax.imshow(fa[:,:,fa.shape[2]//2].T,origin="lower",vmin=0,vmax=1,cmap="gray")
    ax.set_title("A. Fractional anisotropy");fig.colorbar(im,ax=ax,shrink=.7)
    ax=fig.add_subplot(222)
    im=ax.imshow(md[:,:,md.shape[2]//2].T*1000,origin="lower",cmap="viridis")
    ax.set_title("B. Mean diffusivity (10⁻³ mm²/s)");fig.colorbar(im,ax=ax,shrink=.7)
    ax=fig.add_subplot(223,projection="3d")
    for t in tracks:
        ax.plot(*t.T,color="#24455b",alpha=.75)
    ax.set(xlabel="R (mm)",ylabel="A (mm)",zlabel="S (mm)",title="C. Deterministic tracks")
    ax=fig.add_subplot(224)
    im=ax.imshow(w,cmap="Blues")
    ax.set_xticks(range(len(ids)),ids);ax.set_yticks(range(len(ids)),ids)
    ax.set(xlabel="Label",ylabel="Label",title="D. Streamline-count matrix")
    fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle("Synthetic diffusion phantom — educational demonstration")
    for ext in ("png","svg"):
        fig.savefig(out/f"diffusion_qc.{ext}",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("outputs"))
    figures(p.parse_args().folder)
