#!/usr/bin/env python3
"""Cost-sensitive learning-to-defer baseline under matched betting-LTT."""

from __future__ import annotations

import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

ROOT=Path(__file__).resolve().parents[1]; SRC=ROOT/"src"
for p in [ROOT,SRC]:
    if str(p) not in sys.path: sys.path.insert(0,str(p))

from geoacquire.routing import VALUE_FEATURES, descriptor_features, make_scaffold_folds  # noqa:E402
from geoacquire.routing import value_model_params, value_spearman  # noqa:E402
from experiments.acquisition_baselines import (  # noqa:E402
    DEFAULT_BUDGETS,DEFAULT_EPSILONS,DEFAULT_SEEDS,aligned_split,evaluate,make_candidates,
    prepare_scores,read_oof,regression_scale,summarize_by_seed,summarize_main,summarize_tasks,write_table,
)
from experiments.betting_benchmark import certify  # noqa:E402
from geoacquire.tdc_io import task_label  # noqa:E402
from geoacquire.utils import ensure_dirs,load_yaml,write_json  # noqa:E402

METHODS={
    "Random_Betting_LTT":("random","betting_fixed_sequence"),
    "Uncertainty_Betting_LTT":("uncertainty","betting_fixed_sequence"),
    "CostSensitive_L2D_Betting_LTT":("cost_sensitive_l2d","betting_fixed_sequence"),
    "GeoAcquire_OOFValue_Betting_LTT":("geo_value","betting_fixed_sequence"),
}

def parse_args():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--config",default="configs/tdc22.yaml")
    p.add_argument("--run-name",default="deferral_benchmark"); p.add_argument("--policy-run-name",default="tdc22_predictions")
    p.add_argument("--value-run-name",default="tdc22_oof"); p.add_argument("--tasks",nargs="*",default=None)
    p.add_argument("--seeds",nargs="*",type=int,default=None); p.add_argument("--budgets",nargs="*",type=float,default=None)
    p.add_argument("--epsilons",nargs="*",type=float,default=None); p.add_argument("--delta",type=float,default=.05); p.add_argument("--max-workers",type=int,default=24)
    p.add_argument("--lgbm-n-jobs",type=int,default=3); p.add_argument("--value-trees",type=int,default=400); p.add_argument("--value-learning-rate",type=float,default=.03)
    p.add_argument("--value-num-leaves",type=int,default=31); p.add_argument("--value-min-child-samples",type=int,default=10); p.add_argument("--cv-folds",type=int,default=5)
    return p.parse_args()

def fit_classifier(x,y,w,seed,args):
    params=value_model_params(args,seed); m=LGBMClassifier(**params)
    m.fit(x,y,sample_weight=w); return m

def l2d_scores(oof,split_frames,split_f0,task_type,seed,args):
    cols=[f"valuefeat_{c}" for c in VALUE_FEATURES]
    x=oof[cols].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(np.float32)
    d=pd.to_numeric(oof.delta_loss,errors="coerce").to_numpy(float); y=(d>0).astype(int); w=.05+np.abs(d)
    if len(np.unique(y))<2:
        oof_score=np.full(len(y),float(y[0])); split_score={k:np.full(len(v),float(y[0])) for k,v in split_frames.items()}
    else:
        frame=pd.DataFrame({"proper_row_id":np.arange(len(oof)),"smiles":oof.smiles.astype(str),"y":y})
        fs=make_scaffold_folds(frame,min(int(args.cv_folds),max(2,len(oof)//20)),seed+313)
        oof_score=np.full(len(y),np.nan)
        for i,ho in enumerate(fs):
            tr=np.asarray(sorted(set(range(len(y)))-set(map(int,ho))),int); ho=np.asarray(ho,int)
            m=fit_classifier(x[tr],y[tr],w[tr],seed+1009+i,args); oof_score[ho]=m.predict_proba(x[ho])[:,1]
        oof_score=np.nan_to_num(oof_score,nan=float(np.average(y,weights=w)))
        m=fit_classifier(x,y,w,seed+1707,args); split_score={}
        for split,frame2 in split_frames.items():
            f=descriptor_features(frame2.smiles.astype(str).tolist(),split_f0[split],task_type)
            split_score[split]=m.predict_proba(f[VALUE_FEATURES].to_numpy(np.float32))[:,1]
    return oof_score,split_score,{"l2d_positive_fraction":float(y.mean()),"l2d_oof_spearman_to_delta":value_spearman(d,oof_score)}

def run_one(label,task_type,seed,args_dict):
    args=argparse.Namespace(**args_dict); seeds=list(map(int,args.seeds)); budgets=list(map(float,args.budgets)); oof=read_oof(args.value_run_name,label,seed)
    scale=1.0 if task_type=="classification" else regression_scale(oof); frames={}; f0={}; f1={}
    for split in ["valid","test"]: frames[split],f0[split],f1[split]=aligned_split(args.policy_run_name,label,seed,split)
    oscores,sscores,diag=prepare_scores(label,task_type,seed,seeds,oof,frames,f0,args)
    lo,ls,ld=l2d_scores(oof,frames,f0,task_type,seed,args); oscores["cost_sensitive_l2d"]=lo
    for split in ["valid","test"]: sscores[split]["cost_sensitive_l2d"]=ls[split]
    diag.update(ld); cache={}
    for family in sorted(set(x[0] for x in METHODS.values())):
        for split in ["valid","test"]: cache[family,split]=make_candidates(family,oscores[family],sscores[split][family],frames[split],f0[split],f1[split],task_type,scale,budgets)
    rows=[]; details=[]
    for method,(family,calibrator) in METHODS.items():
        for eps in args.epsilons:
            selected,det=certify(cache[family,"valid"],float(eps),float(args.delta),calibrator)
            det.insert(0,"task",label);det.insert(1,"task_type",task_type);det.insert(2,"seed",seed);det.insert(3,"method",method);det.insert(4,"acquisition_family",family);details.extend(det.to_dict("records"))
            rows.append(evaluate(label,task_type,seed,float(eps),float(args.delta),method,family,calibrator,selected,cache[family,"valid"],cache[family,"test"],frames["test"],det,diag))
    return rows,details

def main():
    args=parse_args();cfg=load_yaml(args.config);args.seeds=list(map(int,args.seeds or cfg.get("seeds") or DEFAULT_SEEDS));args.budgets=list(map(float,args.budgets or DEFAULT_BUDGETS));args.epsilons=list(map(float,args.epsilons or DEFAULT_EPSILONS))
    filt=set(args.tasks or []);tasks=[(task_label(s),str(s.get("type","regression"))) for s in cfg.get("tasks",[]) if not filt or task_label(s) in filt or str(s.get("name")) in filt]
    ensure_dirs("reports","reports/tables",Path("artifacts")/args.run_name);jobs=[(t,k,s,vars(args).copy()) for t,k in tasks for s in args.seeds];raw=[];details=[]
    with ProcessPoolExecutor(max_workers=min(args.max_workers,len(jobs),max(1,(os.cpu_count() or 64)-30))) as pool:
        fs={pool.submit(run_one,*j):j[:3] for j in jobs}
        for i,f in enumerate(as_completed(fs),1): r,d=f.result();raw.extend(r);details.extend(d);print(json.dumps({"completed":i,"total":len(jobs),"task":fs[f][0],"seed":fs[f][2]}),flush=True)
    raw=pd.DataFrame(raw).sort_values(["epsilon","method","task","seed"]);details=pd.DataFrame(details).sort_values(["epsilon","method","task","seed","candidate_index"])
    byseed=summarize_by_seed(raw);main=summarize_main(byseed);bytask=summarize_tasks(raw);base=Path("reports/tables")/f"table_{args.run_name}"
    write_table(raw,base.with_suffix(".csv"));write_table(details,base.with_name(base.name+"_candidate_tests.csv"));write_table(byseed,base.with_name(base.name+"_by_seed.csv"));write_table(main,base.with_name(base.name+"_main.csv"));write_table(bytask,base.with_name(base.name+"_by_task.csv"))
    report=Path("reports")/f"{args.run_name}_analysis.md";report.write_text("\n".join(["# cached Cost-Sensitive Learning-to-Defer Benchmark","","The L2D score predicts which frozen expert has lower OOF loss, weighted by paired-loss magnitude. All methods use identical betting-LTT.","",main.to_markdown(index=False)])+"\n",encoding="utf-8")
    write_json(Path("artifacts")/args.run_name/"summary.json",{"run_name":args.run_name,"tasks":[t for t,_ in tasks],"seeds":args.seeds,"rows":len(raw),"report":str(report)});print(report.read_text(encoding="utf-8"))

if __name__=="__main__":main()
