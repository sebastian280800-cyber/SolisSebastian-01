"""Visualize known-response CSD reconstruction and stochastic tracking."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib


def figures(folder):
    folder=Path(folder)
    a=np.load(folder/"fod_samples.npz")
    vertices,fod=a["vertices"],a["fod"]
    tracks=nib.streamlines.load(str(folder/"tracks.tck")).streamlines
    w=np.loadtxt(folder/"connectivity.csv",delimiter=",")
    fig=plt.figure(figsize=(11,8),layout="constrained")
    for i,title in [(0,"A. Single-fiber FOD"),(2,"B. Crossing-fiber FOD")]:
        ax=fig.add_subplot(2,2,1 if i==0 else 2,projection="3d")
        f=fod[i]/max(fod[i].max(),1e-12)
        xyz=vertices*f[:,None]
        ax.scatter(*xyz.T,c=f,cmap="viridis",s=10,vmin=0,vmax=1)
        if i==2:
            d=a["tensor_dirs"][i]
            ax.plot(*np.stack([-d,d]).T,color="#b45309",linewidth=2,label="DTI principal axis")
            ax.legend(loc="upper left",fontsize=8)
        ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),xlabel="x",ylabel="y",zlabel="z",title=title)
        ax.set_box_aspect((1,1,1))
    ax=fig.add_subplot(223)
    tissue=nib.load(str(folder/"tissue.nii.gz")).get_fdata()
    ax.imshow((tissue[:,:,2]>0).T,origin="lower",cmap="Greys",alpha=.22)
    for t in tracks:
        ax.plot(t[:,0],t[:,1],color="#24455b",alpha=.18,linewidth=.7)
    ax.set(xlabel="x (mm)",ylabel="y (mm)",title="C. Stochastic streamlines (projection)",xlim=(0,14),ylim=(0,14))
    ax.set_aspect("equal")
    ax=fig.add_subplot(224)
    im=ax.imshow(w,cmap="Blues")
    ax.set_xticks(range(4),["L","R","I","S"])
    ax.set_yticks(range(4),["L","R","I","S"])
    ax.set_title("D. Endpoint counts")
    for i in range(4):
        for j in range(4):
            ax.text(j,i,int(w[i,j]),ha="center",va="center",color="white" if w[i,j]>.6*w.max() else "black")
    fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle("Synthetic crossing-fiber reconstruction — not clinical data")
    out=folder/"figures";out.mkdir(exist_ok=True)
    for ext in ("png","svg"):
        fig.savefig(out/f"crossing_fibers.{ext}",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("outputs"))
    figures(p.parse_args().folder)
