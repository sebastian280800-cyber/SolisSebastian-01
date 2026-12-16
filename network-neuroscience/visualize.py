"""Plot the synthetic graph, virtual lesions and graph dynamics."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from models import example, synthetic_graph


def figures(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    r=example()
    w,xyz=synthetic_graph()
    strength=np.asarray(r["network"]["strength"])
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    ax=axs[0,0]
    for i,j in zip(*np.where(np.triu(w,1)>0)):
        ax.plot(xyz[[i,j],0],xyz[[i,j],1],color=".65",linewidth=.4+w[i,j]/2,zorder=1)
    points=ax.scatter(xyz[:,0],xyz[:,1],c=strength,s=35+strength*12,cmap="viridis",zorder=2)
    fig.colorbar(points,ax=ax,label="Node strength",shrink=.8)
    ax.set_aspect("equal")
    ax.set_title("A. Weighted synthetic network")
    ax.set_axis_off()

    ax=axs[0,1]
    labels=["Baseline","Hub isolated","Peripheral isolated"]
    hub,peripheral=r["hub_lesion"],r["peripheral_lesion"]
    values=[hub["baseline_efficiency"],hub["post_lesion_efficiency"],peripheral["post_lesion_efficiency"]]
    ax.bar(labels,values,color=[".55","#24455b","#7493a4"])
    ax.tick_params(axis="x",rotation=15)
    ax.set(ylabel="Global efficiency",title="B. Virtual lesion perturbation")

    ax=axs[1,0]
    states=np.array(r["heat_states"])
    for i in range(states.shape[1]):
        ax.plot(r["heat_times"],states[:,i],color="#24455b" if i==0 else ".7",linewidth=2 if i==0 else .7)
    ax.set(xlabel="Model time",ylabel="Node state",title="C. Mass-conserving graph diffusion")

    ax=axs[1,1]
    ax.plot(r["heat_times"],states.sum(axis=1),label="Heat diffusion",color=".5",linestyle="--")
    ax.plot(r["reaction_times"],np.asarray(r["reaction_states"]).sum(axis=1),label="Reaction–diffusion",color="#24455b")
    ax.set(xlabel="Model time",ylabel="Total state",title="D. Illustrative growth dynamics")
    ax.legend(frameon=False)
    for a in axs.flat:
        a.spines[["top","right"]].set_visible(False)
    fig.suptitle("Synthetic network models — not clinical predictions")
    for ext in ("png","svg"):
        fig.savefig(folder/f"network_models.{ext}",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/figures"))
    figures(p.parse_args().output_dir)
