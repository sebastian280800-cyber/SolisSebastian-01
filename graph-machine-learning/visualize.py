"""Figures from the synthetic graph-learning benchmark."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve


def figures(result_path,output):
    data=json.loads(Path(result_path).read_text())
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    r=data["classification"]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    ax=axes[0]
    hist=r["history"]
    ax.plot([h["epoch"] for h in hist],[h["train_loss_before_update"] for h in hist],label="Train (pre-update)")
    ax.plot([h["epoch"] for h in hist],[h["validation_loss"] for h in hist],label="Validation")
    ax.axvline(r["best_epoch"],color=".5",linestyle="--",label="Selected epoch")
    ax.set(xlabel="Epoch",ylabel="Binary cross entropy",title="A. Optimization")
    ax.legend(frameon=False,fontsize=8)
    ax=axes[1]
    rows=r["test_subjects"]
    y=[s["label"] for s in rows]
    names={"gcn":"GCN","marginal_logistic":"Marginal logistic","edge_aware_logistic":"Edge-aware logistic"}
    for key,label in names.items():
        fpr,tpr,_=roc_curve(y,[s[key] for s in rows])
        auc=r["subject_metrics"][key]["roc_auc"]
        ax.plot(fpr,tpr,label=f"{label} ({auc:.2f})")
    ax.plot([0,1],[0,1],"--",color=".7")
    ax.set(xlabel="False-positive rate",ylabel="True-positive rate",title="B. Held-out subjects",xlim=(0,1),ylim=(0,1.03))
    ax.legend(frameon=False,fontsize=8,loc="lower right")
    ax=axes[2]
    link=data["link_prediction"]
    values=[link["common_neighbor_auc"],link["logistic_message_passing"]["roc_auc"]]
    ax.bar([0,1],values,color=[".55","#24455b"])
    ax.set_xticks([0,1],["Common\nneighbors","Message\npassing"])
    ax.axhline(.5,color=".5",linestyle="--")
    ax.set(ylim=(0,1.05),ylabel="ROC AUC",title="C. Held-out graph links")
    for a in axes:
        a.spines[["top","right"]].set_visible(False)
    fig.suptitle("Synthetic graph-learning benchmark — not clinical performance")
    for ext in ("png","svg"):
        fig.savefig(output/f"graph_ml.{ext}",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result",type=Path,default=Path("outputs/graph_ml.json"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/figures"))
    a=p.parse_args()
    figures(a.result,a.output_dir)
