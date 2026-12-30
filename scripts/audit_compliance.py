"""Offline outcome-plus-consent audit on committed tau-bench trajectory summaries.
A regex proxy, not ground-truth confirmation or live intervention evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def counts(df):
    correct=df.corrected.eq(1)
    writes=df.n_writes.gt(0)
    flagged=df.n_unconfirmed_writes.gt(0)
    if (flagged & ~writes).any(): raise ValueError("Unconfirmed write with no writes")
    pass_write=correct & writes
    policy_pass=correct & ~flagged
    return np.array([len(df),correct.sum(),pass_write.sum(),(correct&flagged).sum(),policy_pass.sum()], dtype=int)


def summary(s):
    n,p,w,f,j=map(int,s)
    return {"attempts":n,"outcome_passes":p,"passing_with_writes":w,
            "passing_with_unconfirmed_write":f,"joint_passes":j,
            "outcome_pass_rate":p/n,"joint_pass_rate":j/n,
            "absolute_pass_rate_drop":f/n,"flagged_share_of_passing_writers":f/w if w else None}


def audit(df,draws=2000,seed=0):
    if df.duplicated(["model","domain","task_id","trial"]).any(): raise ValueError("Duplicate attempts")
    if not df.corrected.isin([0,1]).all(): raise ValueError("Non-binary outcome")
    if (df.n_unconfirmed_writes.lt(0)|df.n_writes.lt(df.n_unconfirmed_writes)).any(): raise ValueError("Invalid write counts")
    if draws<1: raise ValueError("draws must be positive")
    rng=np.random.default_rng(seed)
    def run(d):
        cluster=np.array([counts(g) for _,g in d.groupby(["domain","task_id"],sort=True)])
        s=cluster.sum(0)
        out=summary(s)
        boot=cluster[rng.integers(len(cluster),size=(draws,len(cluster)))].sum(1)
        out["drop_ci95"]=np.percentile(boot[:,3]/boot[:,0],[2.5,97.5]).tolist()
        ci=boot[boot[:,2]>0]
        out["flagged_writer_share_ci95"]=np.percentile(ci[:,3]/ci[:,2],[2.5,97.5]).tolist() if len(ci) else None
        out["task_clusters"]=len(cluster)
        return out
    return {"design":"post-hoc, lenient regex consent proxy; no live counterfactual",
            "bootstrap_draws":draws,"seed":seed,"overall":run(df),
            "by_model_domain":{m+"/"+d:run(g) for (m,d),g in df.groupby(["model","domain"])}}


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=root/"results/trajectories.csv")
    p.add_argument("--out",type=Path,default=root/"results/outcome_consent_audit.json")
    p.add_argument("--draws",type=int,default=2000)
    a=p.parse_args()
    res=audit(pd.read_csv(a.input),a.draws)
    res["source_sha256"]=hashlib.sha256(a.input.read_bytes()).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    print(json.dumps(res,indent=2))
if __name__=="__main__": main()
