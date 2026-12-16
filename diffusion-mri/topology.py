"""Fixed-support weight randomization for a synthetic structural network.

AI-assisted methods example. The null shuffles positive edge weights, preserving
binary topology and the weight distribution, but not node strengths.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from pipeline import graph_summary


def weight_null(matrix, repetitions=999, seed=42):
    w=np.asarray(matrix,float)
    observed=graph_summary(w)["global_efficiency"]
    if observed is None or repetitions<1 or not isinstance(repetitions,int):
        raise ValueError("need at least two nodes and positive integer repetitions")
    i,j=np.where(np.triu(w,1)>0)
    values=w[i,j]
    if len(values)<2 or np.ptp(values)==0:
        raise ValueError("null requires at least two unequal positive edge weights")
    rng=np.random.default_rng(seed)
    scores=[]
    for _ in range(repetitions):
        permuted=np.zeros_like(w)
        permuted[i,j]=permuted[j,i]=rng.permutation(values)
        scores.append(graph_summary(permuted)["global_efficiency"])
    scores=np.asarray(scores)
    return {"null":"fixed support; permuted positive edge weights",
            "repetitions":repetitions,"seed":seed,"observed_efficiency":observed,
            "null_mean":float(scores.mean()),"null_sd":float(scores.std(ddof=1)) if repetitions>1 else None,
            "upper_tail_monte_carlo_p":float((1+np.count_nonzero(scores>=observed-1e-12))/(repetitions+1)),
            "null_quantiles":np.quantile(scores,[.025,.5,.975]).tolist()}


def example():
    w=np.array([[0,5,1,0,0],[5,0,3,2,0],[1,3,0,4,1],[0,2,4,0,2],[0,0,1,2,0]],float)
    return weight_null(w)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("outputs/weight_null.json"))
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(example(),indent=2,allow_nan=False)+"\n")
