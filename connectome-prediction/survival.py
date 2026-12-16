"""Nested survival modeling with synthetic clinical and connectome features.

AI-assisted educational implementation. No patient data, fitted clinical model,
or claim of clinical utility. Breslow ties, ridge Cox, independent subjects.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold


def synthetic_cohort(n=180, seed=42):
    """One row per invented subject; event times depend on an artificial risk."""
    if not isinstance(n,int) or n<60:
        raise ValueError("at least 60 synthetic subjects required")
    rng=np.random.default_rng(seed)
    age=rng.normal(58,11,n)
    performance=np.clip(rng.normal(80,12,n),40,100)
    volume=rng.lognormal(3.1,.55,n)
    latent=rng.normal(size=n)
    strength=[]; inter=[]
    for z in latent:
        w=np.zeros((8,8))
        i,j=np.triu_indices(8,1)
        weights=np.exp(rng.normal(0,.25,len(i))+.35*z*(i//4!=j//4))
        w[i,j]=w[j,i]=weights
        strength.append(w.sum(1).mean())
        inter.append(w[:4,4:].sum()/weights.sum())
    x=np.column_stack([age,performance,np.log1p(volume),strength,inter])
    lp=.025*(age-58)-.035*(performance-80)+.35*(np.log1p(volume)-3.1)+.75*latent
    failure=rng.exponential(18*np.exp(-lp))
    censor=rng.uniform(6,42,n)
    time=np.minimum(failure,censor)
    event=(failure<=censor).astype(int)
    # Missingness is artificial and introduced independently of the outcome.
    x[rng.random(x.shape)<.035]=np.nan
    return x,time,event


def validate_survival(time,event):
    t,e=np.asarray(time,float),np.asarray(event)
    if (t.ndim!=1 or e.shape!=t.shape or len(t)<2 or not np.isfinite(t).all()
            or (t<=0).any() or not np.isin(e,[0,1]).all()):
        raise ValueError("invalid survival data")
    return t,e.astype(int)


def fit_preprocessor(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or np.isinf(x).any() or np.isnan(x).all(axis=0).any():
        raise ValueError("invalid training features or all-missing column")
    median=np.nanmedian(x,axis=0)
    filled=np.where(np.isnan(x),median,x)
    mean=filled.mean(0)
    scale=filled.std(0)
    scale[scale==0]=1
    return median,mean,scale


def transform(x,params):
    median,mean,scale=params
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=len(median) or np.isinf(x).any():
        raise ValueError("feature shape/value mismatch")
    return (np.where(np.isnan(x),median,x)-mean)/scale


def fit_cox(x,time,event,penalty):
    """Ridge Cox with Breslow ties; penalty is on mean event negative log likelihood."""
    t,e=validate_survival(time,event)
    x=np.asarray(x,float)
    if (x.ndim!=2 or len(x)!=len(t) or not np.isfinite(x).all()
            or not e.any() or not np.isfinite(penalty) or penalty<=0):
        raise ValueError("invalid Cox inputs")
    times,counts=np.unique(t[e==1],return_counts=True)
    risk=(t[None,:]>=times[:,None])
    event_sum=x[e==1].sum(0)
    ne=e.sum()
    def objective(beta):
        eta=x@beta
        masked=np.where(risk,eta[None,:],-np.inf)
        logden=logsumexp(masked,axis=1)
        probs=np.exp(masked-logden[:,None])
        val=(counts@logden-event_sum@beta)/ne+.5*penalty*(beta@beta)
        grad=((counts@probs)@x-event_sum)/ne+penalty*beta
        return val,grad
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                 options={"maxiter":300,"ftol":1e-11,"gtol":1e-7})
    if not opt.success:
        raise RuntimeError("Cox optimization failed: "+str(opt.message))
    beta=opt.x
    logden=logsumexp(np.where(risk,(x@beta)[None,:],-np.inf),axis=1)
    log_cumhaz=np.logaddexp.accumulate(np.log(counts)-logden)
    return {"beta":beta,"event_times":times,"log_cumhaz":log_cumhaz}


def predict_risk(model,x,horizon):
    if not np.isfinite(horizon) or horizon<=0:
        raise ValueError("invalid horizon")
    eta=np.asarray(x,float)@model["beta"]
    idx=np.searchsorted(model["event_times"],horizon,side="right")-1
    if idx<0:
        return np.zeros_like(eta)
    h=np.exp(np.clip(model["log_cumhaz"][idx]+eta,-745,35))
    return -np.expm1(-h)


def concordance(time,event,score):
    """Harrell C; strictly earlier observed events define comparable pairs."""
    t,e=validate_survival(time,event)
    s=np.asarray(score,float)
    if s.shape!=t.shape or not np.isfinite(s).all():
        raise ValueError("invalid score")
    pairs=(t[:,None]<t[None,:])&(e[:,None]==1)
    n=int(pairs.sum())
    if n==0:
        return None
    diff=s[:,None]-s[None,:]
    return float(((diff>0)&pairs).sum()/n+.5*((diff==0)&pairs).sum()/n)


def km_curve(time,event):
    t,e=validate_survival(time,event)
    unique=np.unique(t[e==1])
    if not len(unique):
        return unique,np.array([],float)
    risk=(t[None,:]>=unique[:,None]).sum(1)
    deaths=((t[None,:]==unique[:,None])&(e[None,:]==1)).sum(1)
    return unique,np.cumprod(1-deaths/risk)


def step_value(curve,at,left=False):
    t,s=curve
    a=np.asarray(at,float)
    index=np.searchsorted(t,a,side="left" if left else "right")-1
    if not len(s):
        return np.ones_like(a)
    return np.where(index<0,1.,s[np.maximum(index,0)])


def ipcw_brier(train_t,train_e,test_t,test_e,risk,horizon):
    """Fixed-horizon Brier score with censor KM fitted on outer training only."""
    t,e=validate_survival(test_t,test_e)
    tr,ev=validate_survival(train_t,train_e)
    p=np.asarray(risk,float)
    if (p.shape!=t.shape or not np.isfinite(p).all() or (p<0).any() or (p>1).any()
            or not np.isfinite(horizon) or horizon<=0):
        raise ValueError("invalid risk or horizon")
    g=km_curve(tr,1-ev)
    cases=(t<=horizon)&(e==1)
    controls=t>horizon
    g_cases=step_value(g,t[cases],left=True)
    g_h=float(step_value(g,horizon))
    # Do not extrapolate beyond the training follow-up or zero censor support.
    if horizon>=tr.max() or g_h<=1e-8 or (g_cases<=1e-8).any():
        return None
    return float((np.sum((1-p[cases])**2/g_cases)+np.sum(p[controls]**2/g_h))/len(t))


def choose_penalty(x,t,e,penalties,seed,inner_folds):
    splitter=StratifiedKFold(inner_folds,shuffle=True,random_state=seed)
    scores={str(p):[] for p in penalties}
    for a,b in splitter.split(x,e):
        prep=fit_preprocessor(x[a]);xa=transform(x[a],prep);xb=transform(x[b],prep)
        for penalty in penalties:
            m=fit_cox(xa,t[a],e[a],penalty)
            c=concordance(t[b],e[b],xb@m["beta"])
            if c is None:
                raise ValueError("no comparable validation pairs")
            scores[str(penalty)].append(c)
    selected=max(penalties,key=lambda p:(np.mean(scores[str(p)]),p))
    return selected,{k:float(np.mean(v)) for k,v in scores.items()}


def calibration_groups(time,event,risk,horizon,bins=4):
    """Descriptive OOF risk groups; observed event risk via within-bin KM."""
    order=np.argsort(risk,kind="stable")
    rows=[]
    for ix in np.array_split(order,bins):
        if len(ix)<2:
            continue
        # Follow-up at the horizon is required for a reported KM estimate.
        observed=None if np.max(time[ix])<horizon else 1-float(step_value(km_curve(time[ix],event[ix]),horizon))
        rows.append({"n":int(len(ix)),"mean_predicted":float(np.mean(risk[ix])),
                     "km_event_risk":observed})
    return rows


def nested_evaluation(x,time,event,horizon=12.,seed=42,outer_folds=5,inner_folds=3,
                      penalties=(.01,.1,1.)):
    t,e=validate_survival(time,event)
    x=np.asarray(x,float)
    if (x.shape!=(len(t),5) or np.isinf(x).any() or not np.isfinite(horizon) or horizon<=0
            or not len(penalties) or any(not np.isfinite(p) or p<=0 for p in penalties)):
        raise ValueError("expected five feature columns and positive penalties/horizon")
    outer=StratifiedKFold(outer_folds,shuffle=True,random_state=seed)
    specifications={"clinical":[0,1],"clinical_imaging":[0,1,2],"multimodal":[0,1,2,3,4]}
    result={name:{"folds":[],"oof_risk":np.full(len(t),np.nan)} for name in specifications}
    assignment=np.full(len(t),-1,int)
    for fold,(a,b) in enumerate(outer.split(x,e)):
        assignment[b]=fold
        for name,cols in specifications.items():
            z=x[:,cols]
            selected,inner=choose_penalty(z[a],t[a],e[a],penalties,seed+fold,inner_folds)
            prep=fit_preprocessor(z[a]);za=transform(z[a],prep);zb=transform(z[b],prep)
            m=fit_cox(za,t[a],e[a],selected)
            lp=zb@m["beta"]
            risk=predict_risk(m,zb,horizon)
            result[name]["oof_risk"][b]=risk
            result[name]["folds"].append({"fold":fold,"n_train":len(a),"n_test":len(b),
                "selected_penalty":selected,"inner_mean_c":inner,
                "harrell_c":concordance(t[b],e[b],lp),
                "ipcw_brier":ipcw_brier(t[a],e[a],t[b],e[b],risk,horizon)})
    for name,r in result.items():
        for key in ("harrell_c","ipcw_brier"):
            values=[f[key] for f in r["folds"] if f[key] is not None]
            r["mean_fold_"+key]=float(np.mean(values)) if values else None
        p=r["oof_risk"]
        if not np.isfinite(p).all():
            raise RuntimeError("incomplete out-of-fold predictions")
        r["calibration"]=calibration_groups(t,e,p,horizon)
        r["oof_risk"]=p.tolist()
    # Paired fold differences, not an inferential CI or hypothesis test.
    paired=[]
    for a,b in zip(result["clinical_imaging"]["folds"],result["multimodal"]["folds"]):
        paired.append({"fold":a["fold"],"delta_c":b["harrell_c"]-a["harrell_c"] if a["harrell_c"] is not None and b["harrell_c"] is not None else None,
                       "delta_brier":b["ipcw_brier"]-a["ipcw_brier"] if a["ipcw_brier"] is not None and b["ipcw_brier"] is not None else None})
    return {"data":"synthetic independent subjects; no clinical validation","n":len(t),
            "events":int(e.sum()),"horizon_model_months":horizon,
            "outer_fold":assignment.tolist(),"models":result,"paired_increment_vs_clinical_imaging":paired}


def example(n=180,seed=42):
    return nested_evaluation(*synthetic_cohort(n,seed),seed=seed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("outputs/survival.json"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--subjects",type=int,default=180)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(example(a.subjects,a.seed),indent=2,allow_nan=False)+"\n")
