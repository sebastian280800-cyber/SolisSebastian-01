"""Graph classification and held-out link prediction on synthetic connectomes.

AI-assisted educational code; all subjects, graphs and outcomes are invented.
A small NumPy GCN uses explicit gradients so the training algorithm is inspectable.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def normalize_adjacency(w):
    """Symmetric normalization D^(-1/2)(A+I)D^(-1/2)."""
    w=np.asarray(w,float)
    if (w.ndim!=2 or w.shape[0]!=w.shape[1] or len(w)<2 or not np.isfinite(w).all()
            or (w<0).any() or not np.allclose(w,w.T,atol=1e-12,rtol=0) or np.any(np.diag(w))):
        raise ValueError("invalid symmetric adjacency")
    a=(w+w.T)/2+np.eye(len(w))
    scale=1/np.sqrt(a.sum(axis=1))
    return scale[:,None]*a*scale[None,:]


def synthetic_subjects(groups=80,visits=2,seed=42):
    """Balanced latent labels, repeated observations, permuted node indices.

    Labels control homophily of a signed node feature on a 12-node cycle.
    Graph density and node-feature marginal distributions are similar by design.
    Subject-level shifts create dependence between repeated observations.
    """
    if not isinstance(groups,int) or groups<12 or groups%2 or not isinstance(visits,int) or visits<1:
        raise ValueError("need an even number of >=12 groups and positive visits")
    rng=np.random.default_rng(seed)
    n=12; records=[]
    for group in range(groups):
        label=group%2
        pattern=np.r_[np.ones(n//2),-np.ones(n//2)] if label else np.tile([1.,-1.],n//2)
        pattern=np.roll(pattern,rng.integers(n))*rng.choice([-1.,1.])
        shift=rng.normal(0,.15,n)
        for visit in range(visits):
            w=np.zeros((n,n))
            i=np.arange(n);j=(i+1)%n
            w[i,j]=w[j,i]=rng.uniform(.8,1.2,n)
            x=np.column_stack((pattern+shift+rng.normal(0,.15,n),np.ones(n)))
            order=rng.permutation(n)
            records.append({"group":group,"visit":visit,"label":label,
                            "w":w[np.ix_(order,order)],"x":x[order]})
    return records


def split_groups(records,seed=42):
    """Stratified 60/20/20 partition by subject, never by visit."""
    label_by_group={}
    for r in records:
        g,y=r["group"],r["label"]
        if g in label_by_group and label_by_group[g]!=y:
            raise ValueError("inconsistent group label")
        label_by_group[g]=y
    if set(label_by_group.values())!={0,1}:
        raise ValueError("binary labels required")
    rng=np.random.default_rng(seed)
    splits=[set(),set(),set()]
    for label in (0,1):
        ids=np.array(sorted(g for g,y in label_by_group.items() if y==label))
        if len(ids)<5:
            raise ValueError("insufficient groups per class")
        ids=rng.permutation(ids)
        a=int(.6*len(ids)); b=int(.8*len(ids))
        for target,part in zip(splits,(ids[:a],ids[a:b],ids[b:])):
            target.update(part.tolist())
    return tuple([r for r in records if r["group"] in ids] for ids in splits)


def batch(records):
    return (np.stack([normalize_adjacency(r["w"]) for r in records]),
            np.stack([r["x"] for r in records]),
            np.asarray([r["label"] for r in records],float))


def initialize(seed=42,hidden=12):
    rng=np.random.default_rng(seed)
    return [rng.normal(0,.5,(2,hidden)),np.zeros(hidden),
            rng.normal(0,np.sqrt(2/hidden),(hidden,hidden)),np.zeros(hidden),
            rng.normal(0,.2,hidden),np.zeros(1)]


def forward(s,x,params):
    w1,b1,w2,b2,w3,b3=params
    sx=s@x
    z1=sx@w1+b1; h1=np.maximum(z1,0)
    sh=s@h1
    z2=sh@w2+b2; h2=np.maximum(z2,0)
    pooled=h2.mean(axis=1)
    logits=pooled@w3+b3[0]
    return logits,(sx,z1,sh,z2,pooled),h2


def loss_gradient(s,x,y,params):
    """Binary cross entropy and explicit backpropagation through two GCN layers."""
    logits,(sx,z1,sh,z2,pooled),_=forward(s,x,params)
    w1,b1,w2,b2,w3,b3=params
    loss=float(np.mean(np.logaddexp(0,logits)-y*logits))
    dl=(expit(logits)-y)/len(y)
    gw3=pooled.T@dl; gb3=np.array([dl.sum()])
    dz2=dl[:,None,None]*w3[None,None,:]/x.shape[1]*(z2>0)
    gw2=np.einsum("bni,bnj->ij",sh,dz2);gb2=dz2.sum(axis=(0,1))
    dz1=(s.transpose(0,2,1)@(dz2@w2.T))*(z1>0)
    gw1=np.einsum("bni,bnj->ij",sx,dz1);gb1=dz1.sum(axis=(0,1))
    return loss,[gw1,gb1,gw2,gb2,gw3,gb3]


def fit_gcn(train,validation,seed=42,epochs=250,lr=.08):
    """Full-batch gradient descent; select epoch using validation loss only."""
    if not isinstance(epochs,int) or epochs<1 or not np.isfinite(lr) or lr<=0:
        raise ValueError("invalid training settings")
    tr,va=batch(train),batch(validation)
    p=initialize(seed); best=None; best_loss=np.inf; history=[]
    for epoch in range(1,epochs+1):
        loss,grad=loss_gradient(*tr,p)
        p=[a-lr*g for a,g in zip(p,grad)]
        logits=forward(va[0],va[1],p)[0]
        val=float(np.mean(np.logaddexp(0,logits)-va[2]*logits))
        history.append({"epoch":epoch,"train_loss_before_update":loss,"validation_loss":val})
        if val<best_loss:
            best_loss=val; best=[a.copy() for a in p]; best_epoch=epoch
    return best,best_epoch,history


def graph_features(records,topological=False):
    rows=[]
    for r in records:
        w,x=r["w"],r["x"][:,0]
        row=[x.mean(),x.std(),w.sum(axis=1).mean(),w.sum(axis=1).std()]
        if topological:
            i,j=np.where(np.triu(w,1)>0)
            row.append(float(np.average(x[i]*x[j],weights=w[i,j])))
        rows.append(row)
    return np.asarray(rows)


def metrics(y,p):
    return {"roc_auc":float(roc_auc_score(y,p)),
            "average_precision":float(average_precision_score(y,p)),
            "balanced_accuracy":float(balanced_accuracy_score(y,p>=.5)),
            "brier":float(brier_score_loss(y,p))}


def classification(train,validation,test,seed=42,epochs=250):
    p,best_epoch,history=fit_gcn(train,validation,seed,epochs)
    s,x,y=batch(test)
    logits,_,embeddings=forward(s,x,p)
    predictions={"gcn":expit(logits)}
    for name,topological in (("marginal_logistic",False),("edge_aware_logistic",True)):
        baseline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        baseline.fit(graph_features(train,topological),[r["label"] for r in train])
        predictions[name]=baseline.predict_proba(graph_features(test,topological))[:,1]
    # Average visit probabilities before subject-level evaluation.
    groups=sorted(set(r["group"] for r in test))
    subject_y=np.array([next(r["label"] for r in test if r["group"]==g) for g in groups])
    subject_p={name:np.array([v[[r["group"]==g for r in test]].mean() for g in groups])
               for name,v in predictions.items()}
    return {"best_epoch":best_epoch,"history":history,
            "subject_metrics":{name:metrics(subject_y,v) for name,v in subject_p.items()},
            "test_subjects":[{"group":g,"label":int(subject_y[i]),
                              **{name:float(v[i]) for name,v in subject_p.items()}} for i,g in enumerate(groups)],
            "node_embedding_shape":list(embeddings.shape)}


def masked_edges(w,seed=42,fraction=.25):
    """Remove positive edges before feature construction; sample true nonedges."""
    w=np.asarray(w,float)
    normalize_adjacency(w)
    if not 0<fraction<1:
        raise ValueError("invalid edge holdout fraction")
    rng=np.random.default_rng(seed)
    positives=np.argwhere(np.triu(w>0,1))
    negatives=np.argwhere(np.triu(w==0,1))
    n=max(1,int(len(positives)*fraction))
    if len(positives)<2 or n>=len(positives) or len(negatives)<n:
        raise ValueError("insufficient edges/nonedges")
    pos=positives[rng.choice(len(positives),n,replace=False)]
    neg=negatives[rng.choice(len(negatives),n,replace=False)]
    masked=w.copy()
    masked[pos[:,0],pos[:,1]]=masked[pos[:,1],pos[:,0]]=0
    return masked,np.vstack([pos,neg]),np.r_[np.ones(n,int),np.zeros(n,int)]


def link_features(records,seed):
    """Fixed message-passing embeddings, built only on each masked graph."""
    features=[];targets=[]
    for k,r in enumerate(records):
        a,pairs,y=masked_edges(r["w"],seed+k)
        s=normalize_adjacency(a); x=r["x"]
        z=np.column_stack((x,s@x,s@s@x))
        i,j=pairs.T
        binary=(a>0).astype(float)
        common=(binary@binary)[i,j]
        features.append(np.column_stack((common,(z[i]*z[j]).sum(axis=1),
                                        np.abs(z[i]-z[j]).sum(axis=1),binary.sum(1)[i]+binary.sum(1)[j])))
        targets.append(y)
    return np.vstack(features),np.concatenate(targets)


def link_prediction(train,test):
    x,y=link_features(train,1000)
    xt,yt=link_features(test,2000)
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(x,y)
    p=model.predict_proba(xt)[:,1]
    return {"test_pairs":int(len(yt)),"logistic_message_passing":metrics(yt,p),
            "common_neighbor_auc":float(roc_auc_score(yt,xt[:,0])),
            "common_neighbor_ap":float(average_precision_score(yt,xt[:,0]))}


def example(groups=80,seed=42,epochs=250):
    train,val,test=split_groups(synthetic_subjects(groups=groups,seed=seed),seed)
    return {"data":"invented repeated-subject connectomes; synthetic labels",
            "seed":seed,"split_groups":{name:sorted(set(r["group"] for r in rows))
                                       for name,rows in zip(("train","validation","test"),(train,val,test))},
            "classification":classification(train,val,test,seed,epochs),
            "link_prediction":link_prediction(train,test)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/graph_ml.json"))
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=250)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(example(seed=args.seed,epochs=args.epochs),indent=2,allow_nan=False)+"\n")
