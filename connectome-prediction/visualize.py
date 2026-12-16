"""Visualize nested survival benchmark outputs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def figures(result,output):
    r=json.loads(Path(result).read_text())
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    names=["clinical","clinical_imaging","multimodal"]
    labels=["Clinical","Clinical + imaging","Multimodal"]
    colors=[".55","#7493a4","#24455b"]
    fig,ax=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for j,key in enumerate(("harrell_c","ipcw_brier")):
        a=ax[0,j]
        for i,name in enumerate(names):
            vals=[f[key] for f in r["models"][name]["folds"] if f[key] is not None]
            if vals:
                a.scatter(np.full(len(vals),i),vals,color=colors[i],alpha=.6,s=24)
                a.plot([i-.18,i+.18],[np.mean(vals)]*2,color=colors[i],lw=3)
        a.set_xticks(range(3),labels,rotation=12)
        a.set_ylabel("Harrell C" if j==0 else "IPCW Brier score")
        a.set_title("A. Outer-fold discrimination" if j==0 else "B. Outer-fold prediction error")
    a=ax[1,0]
    a.plot([0,1],[0,1],"--",color=".6",label="Ideal")
    for name,label,c in zip(names,labels,colors):
        rows=[x for x in r["models"][name]["calibration"] if x["km_event_risk"] is not None]
        a.plot([x["mean_predicted"] for x in rows],[x["km_event_risk"] for x in rows],"o-",label=label,color=c)
    a.set(xlabel="Mean predicted event risk",ylabel="KM-estimated event risk",xlim=(0,1),ylim=(0,1),
          title=f"C. Descriptive OOF calibration ({r['horizon_model_months']:g} model months)")
    a.legend(frameon=False,fontsize=8)
    a=ax[1,1]
    rows=r["paired_increment_vs_clinical_imaging"]
    for j,key in enumerate(("delta_c","delta_brier")):
        vals=[x[key] for x in rows if x[key] is not None]
        if vals:
            a.scatter(np.full(len(vals),j),vals,color=colors[j+1],alpha=.7)
            a.plot([j-.18,j+.18],[np.mean(vals)]*2,color=colors[j+1],lw=3)
    a.axhline(0,ls="--",color=".6")
    a.set_xticks([0,1],["Δ C (higher better)","Δ Brier (lower better)"])
    a.set(ylabel="Multimodal minus clinical + imaging",title="D. Paired outer-fold differences")
    for a in ax.flat:
        a.spines[["top","right"]].set_visible(False)
    fig.suptitle("Synthetic survival modeling — not clinical performance")
    for ext in ("png","svg"):
        fig.savefig(output/f"survival_benchmark.{ext}",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result",type=Path,default=Path("outputs/survival.json"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/figures"))
    a=p.parse_args()
    figures(a.result,a.output_dir)
