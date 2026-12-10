from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCAGE_ROOT = ROOT / "external" / "scage"
for path in [ROOT, SRC, SCAGE_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.train_geometry_expert import (  # noqa: E402
    CLASSIFICATION,
    REGRESSION,
    make_model,
    normalize_regression_labels,
    predict as predict_scage,
)
from experiments.oof_utilities import (  # noqa: E402
    VALUE_FEATURES,
    bounded_losses,
    descriptor_features,
    fit_predict_f0,
    make_scaffold_folds,
    zero_one_loss,
)
from geoacquire.metrics import classification_metrics, regression_metrics  # noqa: E402
from geoacquire.tdc_io import load_task, task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, set_seed, write_json  # noqa: E402


DEFAULT_TASKS = ["ESOL", "FreeSolv", "Lipophilicity", "TDC_AqSolDB", "TDC_BBB", "QMugs_dipole"]
DEFAULT_SEEDS = [2027, 2039, 2053]
DEFAULT_BUDGETS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dev6.yaml")
    p.add_argument("--run-name", default="dev6_predictions")
    p.add_argument("--value-run-name", default="dev6_oof")
    p.add_argument("--scage-run-name", default="scage_pretrained")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--gpus", nargs="*", type=int, default=None)
    p.add_argument("--budgets", nargs="*", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--torch-num-threads", type=int, default=int(os.environ.get("TORCH_NUM_THREADS", "24")))
    p.add_argument("--ecfp-radius", type=int, default=2)
    p.add_argument("--ecfp-bits", type=int, default=2048)
    p.add_argument("--lgbm-n-jobs", type=int, default=4)
    p.add_argument("--value-trees", type=int, default=400)
    p.add_argument("--value-learning-rate", type=float, default=0.03)
    p.add_argument("--value-num-leaves", type=int, default=31)
    p.add_argument("--value-min-child-samples", type=int, default=10)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--timeout-s", type=int, default=1800)
    p.add_argument("--smoke-n", type=int, default=None)
    p.add_argument("--force-predict", action="store_true")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--task", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--split", choices=["valid", "test"], default=None)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def selected_tasks(cfg: dict[str, Any], names: set[str] | None) -> list[dict[str, Any]]:
    out = []
    for task in cfg.get("tasks", []):
        label = task_label(task)
        if names and label not in names and str(task.get("name")) not in names:
            continue
        out.append(dict(task))
    return out


def clean_split(df: pd.DataFrame, task_type: str, smoke_n: int | None = None) -> pd.DataFrame:
    out = df.dropna(subset=["smiles", "y"]).copy().reset_index(drop=True)
    out["smiles"] = out["smiles"].astype(str)
    if task_type == CLASSIFICATION:
        out["y"] = out["y"].astype(int)
    else:
        out["y"] = pd.to_numeric(out["y"], errors="coerce")
        out = out.dropna(subset=["y"]).reset_index(drop=True)
    if smoke_n is not None and len(out) > int(smoke_n):
        out = out.iloc[: int(smoke_n)].copy().reset_index(drop=True)
    return out


def value_model_params(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    return {
        "n_estimators": int(args.value_trees),
        "learning_rate": float(args.value_learning_rate),
        "num_leaves": int(args.value_num_leaves),
        "min_child_samples": int(args.value_min_child_samples),
        "random_state": int(seed),
        "n_jobs": int(args.lgbm_n_jobs),
        "verbose": -1,
    }


def fit_value_model(x: np.ndarray, y: np.ndarray, seed: int, args: argparse.Namespace) -> LGBMRegressor:
    model = LGBMRegressor(**value_model_params(args, seed))
    model.fit(x, y)
    return model


def cv_value_predictions(oof_df: pd.DataFrame, args: argparse.Namespace, seed: int) -> np.ndarray:
    feat_cols = [f"valuefeat_{c}" for c in VALUE_FEATURES if f"valuefeat_{c}" in oof_df.columns]
    if not feat_cols:
        raise RuntimeError("No value feature columns found in OOF label file")
    x = (
        oof_df[feat_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    y = oof_df["delta_loss"].to_numpy(dtype=float)
    cv_frame = pd.DataFrame(
        {
            "proper_row_id": np.arange(len(oof_df), dtype=int),
            "smiles": oof_df["smiles"].astype(str).to_numpy(),
            "y": 0.0,
        }
    )
    folds = make_scaffold_folds(cv_frame, min(int(args.cv_folds), max(2, len(oof_df) // 20)), seed + 313)
    pred = np.full(len(oof_df), np.nan, dtype=float)
    for fold_i, hold_idx in enumerate(folds):
        train_idx = np.asarray(sorted(set(range(len(oof_df))) - set(int(i) for i in hold_idx)), dtype=int)
        if len(train_idx) == 0 or len(hold_idx) == 0:
            continue
        model = fit_value_model(x[train_idx], y[train_idx], seed + 1009 + fold_i, args)
        pred[hold_idx] = model.predict(x[hold_idx])
    if np.isnan(pred).any():
        fallback = float(np.nanmean(pred)) if np.isfinite(np.nanmean(pred)) else float(np.mean(y))
        pred = np.where(np.isnan(pred), fallback, pred)
    return pred


def value_spearman(y: np.ndarray, pred: np.ndarray) -> float:
    if len(y) < 3 or np.std(y) <= 0 or np.std(pred) <= 0:
        return float("nan")
    rho = spearmanr(y, pred).correlation
    return float(rho if np.isfinite(rho) else np.nan)


def budget_threshold(pred_value: np.ndarray, budget: float) -> float:
    budget = float(np.clip(budget, 0.0, 1.0))
    if budget <= 0.0:
        return float("inf")
    if budget >= 1.0:
        return -float("inf")
    return float(np.quantile(pred_value, 1.0 - budget))


def load_value_oof(value_run_name: str, label: str, seed: int, smoke_n: int | None = None) -> pd.DataFrame:
    path = Path("data/value_labels") / value_run_name / f"{label}_seed_{seed}_oof.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing value OOF file: {path}")
    df = pd.read_csv(path)
    if smoke_n is not None and len(df) > int(smoke_n):
        df = df.iloc[: int(smoke_n)].copy().reset_index(drop=True)
    return df


def task_splits(cfg: dict[str, Any], task_spec: dict[str, Any], args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    split = load_task(
        task_spec,
        cache=cfg.get("tdc_cache", "data/cache/tdc"),
        external_cache=cfg.get("external_cache", "data/cache/external"),
        seed=int(cfg.get("seed", 2027)),
    )
    task_type = str(task_spec.get("type", REGRESSION))
    return {name: clean_split(df, task_type, args.smoke_n) for name, df in split.items()}


def regression_scale(train_df: pd.DataFrame) -> float:
    y = train_df["y"].to_numpy(dtype=float)
    scale = float(np.quantile(y, 0.75) - np.quantile(y, 0.25))
    if scale <= 1.0e-8:
        scale = float(np.max(y) - np.min(y) + 1.0e-6)
    return scale


def load_scage_rows(scage_run_name: str, label: str, split_name: str, smoke_n: int | None) -> list[dict[str, Any]]:
    data_path = Path("artifacts") / scage_run_name / "data" / f"{label}.pkl"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing SCAGE prepared data: {data_path}")
    with data_path.open("rb") as f:
        splits: dict[str, list[dict[str, Any]]] = pickle.load(f)
    rows = splits[split_name]
    if smoke_n is not None:
        rows = rows[: int(smoke_n)]
    return rows


def scage_prediction_path(run_name: str, label: str, seed: int, split_name: str) -> Path:
    return Path("artifacts") / run_name / "scage_predictions" / f"{label}_seed_{seed}_{split_name}.csv"


def export_scage_prediction_worker(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    task_spec = None
    for task in cfg.get("tasks", []):
        label = task_label(task)
        if label == args.task or str(task.get("name")) == args.task:
            task_spec = dict(task)
            break
    if task_spec is None:
        raise RuntimeError(f"Unknown task: {args.task}")
    label = task_label(task_spec)
    task_type = str(task_spec.get("type", REGRESSION))
    if args.seed is None or args.split is None:
        raise RuntimeError("--seed and --split are required for worker mode")
    out_path = scage_prediction_path(args.run_name, label, int(args.seed), str(args.split))
    if out_path.exists() and not args.force_predict:
        print(json.dumps({"skipped": True, "path": str(out_path)}))
        return
    if args.torch_num_threads > 0:
        torch.set_num_threads(int(args.torch_num_threads))
    if torch.cuda.is_available() and int(args.gpu) >= 0:
        torch.cuda.set_device(int(args.gpu))
        device = torch.device(f"cuda:{int(args.gpu)}")
    else:
        device = torch.device("cpu")
    ckpt_path = Path("checkpoints") / args.scage_run_name / f"{label}_seed_{int(args.seed)}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing SCAGE checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_args = argparse.Namespace(**dict(ckpt.get("args", {})))
    model = make_model(model_args).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    rows = load_scage_rows(args.scage_run_name, label, str(args.split), args.smoke_n)
    y_mean = float(ckpt.get("y_mean", 0.0))
    y_std = float(ckpt.get("y_std", 1.0))
    pred_rows = normalize_regression_labels(rows, y_mean, y_std) if task_type == REGRESSION else [copy.deepcopy(r) for r in rows]
    y_true, y_pred, smiles = predict_scage(model, pred_rows, task_type, device, int(args.batch_size), y_mean, y_std)
    ensure_dirs(out_path.parent)
    pd.DataFrame({"smiles": smiles, "y_true": y_true, "y_pred": y_pred}).to_csv(out_path, index=False)
    print(json.dumps({"task": label, "seed": int(args.seed), "split": args.split, "path": str(out_path), "n": int(len(y_pred))}, sort_keys=True))


def run_command(cmd: list[str], log_path: Path, env: dict[str, str], timeout_s: int) -> dict[str, Any]:
    ensure_dirs(log_path.parent)
    t0 = time.time()
    proc = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=timeout_s, check=False)
    log_path.write_text(
        "\n".join(["CMD: " + " ".join(cmd), f"RETURN_CODE: {proc.returncode}", "STDOUT:", proc.stdout, "STDERR:", proc.stderr]),
        encoding="utf-8",
    )
    return {"returncode": int(proc.returncode), "elapsed_s": time.time() - t0, "stdout_tail": proc.stdout[-1000:], "stderr_tail": proc.stderr[-2000:]}


def export_scage_predictions(args: argparse.Namespace, cfg: dict[str, Any], tasks: list[dict[str, Any]], seeds: list[int]) -> list[dict[str, Any]]:
    gpu_ids = args.gpus
    if gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else [-1]
    if not gpu_ids:
        gpu_ids = [-1]
    jobs: list[dict[str, Any]] = []
    existing_rows: list[dict[str, Any]] = []
    for task in tasks:
        label = task_label(task)
        for seed in seeds:
            for split_name in ["valid", "test"]:
                out_path = scage_prediction_path(args.run_name, label, int(seed), split_name)
                if out_path.exists() and not args.force_predict:
                    existing_rows.append(
                        {
                            "task": label,
                            "seed": int(seed),
                            "split": split_name,
                            "gpu": np.nan,
                            "returncode": 0,
                            "skipped_existing": True,
                            "pred_path": str(out_path),
                        }
                    )
                    continue
                jobs.append({"task": label, "seed": int(seed), "split": split_name})
    if not jobs:
        return existing_rows
    pending = deque(jobs)
    available = deque(gpu_ids)
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(gpu_ids))) as ex:
        running = {}
        while pending or running:
            while pending and available:
                gpu = available.popleft()
                job = pending.popleft()
                cmd = [
                    sys.executable,
                    "experiments/fit_value_router.py",
                    "--worker",
                    "--config",
                    args.config,
                    "--run-name",
                    args.run_name,
                    "--value-run-name",
                    args.value_run_name,
                    "--scage-run-name",
                    args.scage_run_name,
                    "--task",
                    job["task"],
                    "--seed",
                    str(job["seed"]),
                    "--split",
                    job["split"],
                    "--gpu",
                    str(gpu),
                    "--batch-size",
                    str(args.batch_size),
                    "--torch-num-threads",
                    str(args.torch_num_threads),
                ]
                if args.smoke_n is not None:
                    cmd.extend(["--smoke-n", str(args.smoke_n)])
                if args.force_predict:
                    cmd.append("--force-predict")
                env = os.environ.copy()
                env["PYTHONPATH"] = f"{SRC}:{SCAGE_ROOT}:{env.get('PYTHONPATH', '')}"
                for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
                    env[key] = "1"
                log_path = Path("logs") / args.run_name / f"scage_predict_{job['task']}_seed_{job['seed']}_{job['split']}.log"
                fut = ex.submit(run_command, cmd, log_path, env, int(args.timeout_s))
                running[fut] = {**job, "gpu": gpu, "log_path": str(log_path)}
            done, _ = wait(running.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                job = running.pop(fut)
                available.append(job["gpu"])
                result = {**job, **fut.result()}
                rows.append(result)
                pd.DataFrame(rows).to_csv(Path("reports/tables") / f"table_{args.run_name}_prediction_jobs.partial.csv", index=False)
                if result["returncode"] != 0:
                    raise RuntimeError(f"SCAGE prediction export failed: {result}")
    return existing_rows + rows


def f0_predictions_for_splits(
    splits: dict[str, pd.DataFrame],
    task_type: str,
    seed: int,
    args: argparse.Namespace,
    model_params: dict[str, Any],
) -> dict[str, np.ndarray]:
    train_df = splits["train"].copy().reset_index(drop=True)
    out = {}
    for split_name in ["valid", "test"]:
        out[split_name] = fit_predict_f0(train_df, splits[split_name], task_type, seed, args, model_params)
    return out


def metric_row(task_type: str, y: np.ndarray, pred: np.ndarray, prefix: str) -> dict[str, float]:
    metrics = classification_metrics(y.astype(int), pred.astype(float)) if task_type == CLASSIFICATION else regression_metrics(y.astype(float), pred.astype(float))
    return {f"{prefix}_{k}": float(v) for k, v in metrics.items()}


def aligned_scage_predictions(run_name: str, label: str, seed: int, split_name: str, expected: pd.DataFrame) -> np.ndarray:
    path = scage_prediction_path(run_name, label, int(seed), split_name)
    if not path.exists():
        raise FileNotFoundError(f"Missing exported SCAGE predictions: {path}")
    pred = pd.read_csv(path)
    if len(pred) != len(expected):
        raise RuntimeError(f"{path} has {len(pred)} rows, expected {len(expected)}")
    if not pred["smiles"].astype(str).reset_index(drop=True).equals(expected["smiles"].astype(str).reset_index(drop=True)):
        raise RuntimeError(f"SMILES order mismatch for {label} seed {seed} split {split_name}")
    return pred["y_pred"].to_numpy(dtype=float)


def safe_ratio(num: float, den: float) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or den <= 1.0e-8:
        return float("nan")
    return float(num / den)


def evaluate_policy(
    label: str,
    task_type: str,
    seed: int,
    split_name: str,
    policy: str,
    budget_target: float | None,
    threshold: float | None,
    y: np.ndarray,
    f0_pred: np.ndarray,
    scage_pred: np.ndarray,
    pred_value: np.ndarray,
    scale: float,
    oof_stats: dict[str, float],
) -> dict[str, Any]:
    if policy == "Always_F0":
        route = np.zeros(len(y), dtype=bool)
    elif policy == "Always_SCAGE":
        route = np.ones(len(y), dtype=bool)
    elif policy == "TaskMeanGate":
        route = np.full(len(y), bool(oof_stats["oof_delta_mean"] > 0.0), dtype=bool)
    elif policy == "Oracle_PositiveDelta":
        f0_loss_tmp = bounded_losses(task_type, y, f0_pred, scale)
        scage_loss_tmp = bounded_losses(task_type, y, scage_pred, scale)
        route = scage_loss_tmp < f0_loss_tmp
    else:
        if threshold is None:
            raise RuntimeError(f"Policy {policy} needs a threshold")
        route = pred_value >= float(threshold)
    policy_pred = np.where(route, scage_pred, f0_pred)
    f0_loss = bounded_losses(task_type, y, f0_pred, scale)
    scage_loss = bounded_losses(task_type, y, scage_pred, scale)
    policy_loss = bounded_losses(task_type, y, policy_pred, scale)
    true_delta = f0_loss - scage_loss
    oracle_loss = np.minimum(f0_loss, scage_loss)
    row: dict[str, Any] = {
        "task": label,
        "task_type": task_type,
        "seed": int(seed),
        "split": split_name,
        "policy": policy,
        "budget_target": float(budget_target) if budget_target is not None else np.nan,
        "threshold_from_oof": float(threshold) if threshold is not None and np.isfinite(threshold) else threshold,
        "n": int(len(y)),
        "cost_fraction": float(np.mean(route)) if len(route) else float("nan"),
        "cost_saving_vs_always_scage": float(1.0 - np.mean(route)) if len(route) else float("nan"),
        "f0_loss_mean": float(np.mean(f0_loss)),
        "scage_loss_mean": float(np.mean(scage_loss)),
        "policy_loss_mean": float(np.mean(policy_loss)),
        "oracle_loss_mean": float(np.mean(oracle_loss)),
        "true_delta_mean": float(np.mean(true_delta)),
        "routed_true_delta_mean": float(np.mean(true_delta[route])) if np.any(route) else float("nan"),
        "captured_delta_mean": float(np.mean(true_delta * route.astype(float))),
        "policy_loss_delta_vs_f0": float(np.mean(f0_loss) - np.mean(policy_loss)),
        "policy_loss_regret_vs_scage": float(np.mean(policy_loss) - np.mean(scage_loss)),
        "policy_loss_regret_vs_oracle": float(np.mean(policy_loss) - np.mean(oracle_loss)),
        "retained_value_fraction": safe_ratio(float(np.mean(true_delta * route.astype(float))), float(np.mean(true_delta))),
        "oracle_cost_fraction": float(np.mean(scage_loss < f0_loss)),
        **oof_stats,
        **metric_row(task_type, y, f0_pred, "f0"),
        **metric_row(task_type, y, scage_pred, "scage"),
        **metric_row(task_type, y, policy_pred, "policy"),
    }
    if task_type == CLASSIFICATION:
        f0_zero = zero_one_loss(y, f0_pred)
        scage_zero = zero_one_loss(y, scage_pred)
        policy_zero = zero_one_loss(y, policy_pred)
        row.update(
            {
                "f0_zero_one_loss_mean": float(np.mean(f0_zero)),
                "scage_zero_one_loss_mean": float(np.mean(scage_zero)),
                "policy_zero_one_loss_mean": float(np.mean(policy_zero)),
                "policy_zero_one_delta_vs_f0": float(np.mean(f0_zero) - np.mean(policy_zero)),
            }
        )
    return row


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["task", "task_type", "policy", "budget_target"]
    metric_cols = [
        c
        for c in df.columns
        if c not in key_cols + ["seed", "split", "threshold_from_oof"]
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    summary = df.groupby(key_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col) for col in summary.columns]
    summary["primary_metric"] = np.where(summary["task_type"].eq(CLASSIFICATION), "auroc", "spearman")
    summary["f0_primary_mean"] = np.where(summary["task_type"].eq(CLASSIFICATION), summary.get("f0_auroc_mean", np.nan), summary.get("f0_spearman_mean", np.nan))
    summary["scage_primary_mean"] = np.where(summary["task_type"].eq(CLASSIFICATION), summary.get("scage_auroc_mean", np.nan), summary.get("scage_spearman_mean", np.nan))
    summary["policy_primary_mean"] = np.where(summary["task_type"].eq(CLASSIFICATION), summary.get("policy_auroc_mean", np.nan), summary.get("policy_spearman_mean", np.nan))
    summary["policy_primary_delta_vs_f0_mean"] = summary["policy_primary_mean"] - summary["f0_primary_mean"]
    return summary.sort_values(["task", "policy", "budget_target"]).reset_index(drop=True)


def select_task_frontier(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not len(summary):
        return pd.DataFrame()
    for task, group in summary.groupby("task", dropna=False):
        g = group.copy()
        candidates = g[g["policy"].astype(str).str.startswith("Budget_")].copy()
        if not len(candidates):
            continue
        for max_cost in [0.1, 0.2, 0.35, 0.5]:
            feasible = candidates[candidates["cost_fraction_mean"] <= max_cost + 1.0e-9].copy()
            if not len(feasible):
                continue
            best = feasible.sort_values(["policy_loss_delta_vs_f0_mean", "cost_fraction_mean"], ascending=[False, True]).iloc[0].to_dict()
            best["max_cost_constraint"] = max_cost
            rows.append(best)
        noninferior = candidates[
            (candidates["cost_fraction_mean"] > 0.0)
            & (candidates["policy_loss_mean_mean"] <= candidates["f0_loss_mean_mean"] + 1.0e-12)
        ].copy()
        if len(noninferior):
            best_save = noninferior.sort_values(["cost_saving_vs_always_scage_mean", "policy_loss_mean_mean"], ascending=[False, True]).iloc[0].to_dict()
            best_save["max_cost_constraint"] = "noninferior_to_f0"
            rows.append(best_save)
    return pd.DataFrame(rows)


def write_report(run_name: str, raw: pd.DataFrame, summary: pd.DataFrame, frontier: pd.DataFrame, pred_jobs: list[dict[str, Any]]) -> None:
    report_cols = [
        "task",
        "primary_metric",
        "policy",
        "budget_target",
        "cost_fraction_mean",
        "cost_saving_vs_always_scage_mean",
        "policy_loss_delta_vs_f0_mean",
        "policy_loss_regret_vs_scage_mean",
        "policy_primary_mean",
        "policy_primary_delta_vs_f0_mean",
        "oof_value_cv_spearman_mean",
    ]
    report_rows = summary[[c for c in report_cols if c in summary.columns]].copy()
    keep = report_rows["policy"].isin(["Always_F0", "Always_SCAGE", "TaskMeanGate", "Budget_0.20", "Budget_0.35", "Budget_0.50", "Oracle_PositiveDelta"])
    report_rows = report_rows[keep].copy()
    for col in report_rows.columns:
        if pd.api.types.is_numeric_dtype(report_rows[col]):
            report_rows[col] = report_rows[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    completed_exports = int(sum(1 for r in pred_jobs if int(r.get("returncode", 0)) == 0))
    total_exports = int(len(pred_jobs))
    learned = raw[raw["policy"].astype(str).str.startswith("Budget_")].copy()
    positive_learned = int((learned.groupby("task")["policy_loss_delta_vs_f0"].max() > 0).sum()) if len(learned) else 0
    summary_budget = summary[summary["policy"].astype(str).str.startswith("Budget_")].copy() if len(summary) else pd.DataFrame()
    strong_loss_tasks = int((summary_budget.groupby("task")["policy_loss_delta_vs_f0_mean"].max() > 0.02).sum()) if len(summary_budget) else 0
    both_metric_and_loss_tasks = int(
        (
            summary_budget[
                (summary_budget["cost_fraction_mean"] > 0.0)
                & (summary_budget["policy_loss_delta_vs_f0_mean"] >= -1.0e-12)
                & (summary_budget["policy_primary_delta_vs_f0_mean"] >= -1.0e-12)
            ]
            .groupby("task")["policy"]
            .nunique()
            .gt(0)
        ).sum()
    ) if len(summary_budget) else 0
    loss_safe_saving = {}
    loss_and_primary_safe_saving = {}
    if len(summary):
        for task, group in summary.groupby("task", dropna=False):
            candidates = group[group["policy"].astype(str).str.startswith("Budget_")].copy()
            candidates = candidates[candidates["cost_fraction_mean"] > 0.0]
            loss_safe = candidates[candidates["policy_loss_delta_vs_f0_mean"] >= -1.0e-12]
            both_safe = loss_safe[loss_safe["policy_primary_delta_vs_f0_mean"] >= -1.0e-12]
            loss_safe_saving[str(task)] = float(loss_safe["cost_saving_vs_always_scage_mean"].max()) if len(loss_safe) else float("nan")
            loss_and_primary_safe_saving[str(task)] = float(both_safe["cost_saving_vs_always_scage_mean"].max()) if len(both_safe) else float("nan")
    frontier_cols = [
        "task",
        "primary_metric",
        "max_cost_constraint",
        "policy",
        "budget_target",
        "cost_fraction_mean",
        "cost_saving_vs_always_scage_mean",
        "policy_loss_delta_vs_f0_mean",
        "policy_loss_regret_vs_scage_mean",
        "policy_primary_mean",
        "policy_primary_delta_vs_f0_mean",
    ]
    frontier_display = frontier[[c for c in frontier_cols if c in frontier.columns]].copy() if len(frontier) else pd.DataFrame()
    for col in frontier_display.columns:
        if pd.api.types.is_numeric_dtype(frontier_display[col]):
            frontier_display[col] = frontier_display[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    lines = [
        "# cached SCAGE Value Policy",
        "",
        "## Protocol",
        "",
        "- Value labels: cached SCAGE OOF labels from the proper-training split.",
        "- Router features: F0-visible RDKit descriptors plus F0 prediction only.",
        "- Thresholds: selected from OOF value predictions at fixed geometry budgets; official test is evaluation-only.",
        "- Experts: F0 ECFP LightGBM and SCAGE pretrained single-conformer expert.",
        "- Cost: fraction of molecules routed to SCAGE after the cheap F0 pass.",
        "",
        "## Display Table",
        "",
        report_rows.to_markdown(index=False) if len(report_rows) else "No rows.",
        "",
        "## Frontier",
        "",
        frontier_display.to_markdown(index=False) if len(frontier_display) else "No feasible frontier rows.",
        "",
        "## Key Findings",
        "",
        f"1. SCAGE prediction export jobs completed: {completed_exports}/{total_exports}.",
        f"2. Learned budget routers produce positive best test bounded-loss delta over F0 on {positive_learned}/{raw['task'].nunique() if len(raw) else 0} tasks; the effect is substantial (>0.02 bounded loss) on {strong_loss_tasks}/{raw['task'].nunique() if len(raw) else 0} tasks.",
        f"3. Budget routers are non-inferior to F0 on both bounded loss and primary metric on {both_metric_and_loss_tasks}/{raw['task'].nunique() if len(raw) else 0} tasks.",
        f"4. Loss-noninferior cost saving versus always-SCAGE by task: {json.dumps(loss_safe_saving, sort_keys=True)}.",
        f"5. Loss-and-primary-noninferior cost saving versus always-SCAGE by task: {json.dumps(loss_and_primary_safe_saving, sort_keys=True)}.",
        "6. BBB and QMugs remain conservative-claim tasks because the average SCAGE loss gain is tiny or negative and cached value predictability is weak.",
        "",
        "## Notes",
        "",
        "- `primary_metric` is Spearman for regression and AUROC for classification.",
        "- This is an empirical cached policy table, not the later LTT-certified risk claim.",
    ]
    Path("reports", f"{run_name}_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_policy(args: argparse.Namespace, cfg: dict[str, Any], tasks: list[dict[str, Any]], seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_params = dict(cfg.get("model", {}))
    model_params.pop("early_stopping_rounds", None)
    budgets = args.budgets or DEFAULT_BUDGETS
    rows: list[dict[str, Any]] = []
    ensure_dirs(Path("artifacts") / args.run_name / "f0_predictions")
    for task_spec in tasks:
        label = task_label(task_spec)
        task_type = str(task_spec.get("type", REGRESSION))
        splits = task_splits(cfg, task_spec, args)
        scale = 1.0 if task_type == CLASSIFICATION else regression_scale(splits["train"])
        for seed in seeds:
            f0_pred = f0_predictions_for_splits(splits, task_type, int(seed), args, model_params)
            for split_name, pred in f0_pred.items():
                out_path = Path("artifacts") / args.run_name / "f0_predictions" / f"{label}_seed_{seed}_{split_name}.csv"
                pd.DataFrame({"smiles": splits[split_name]["smiles"], "y_true": splits[split_name]["y"], "y_pred": pred}).to_csv(out_path, index=False)
            oof_df = load_value_oof(args.value_run_name, label, int(seed), args.smoke_n)
            feat_cols = [f"valuefeat_{c}" for c in VALUE_FEATURES if f"valuefeat_{c}" in oof_df.columns]
            x_oof = (
                oof_df[feat_cols]
                .apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .to_numpy(dtype=np.float32)
            )
            y_oof = oof_df["delta_loss"].to_numpy(dtype=float)
            cv_pred = cv_value_predictions(oof_df, args, int(seed))
            value_model = fit_value_model(x_oof, y_oof, int(seed) + 4243, args)
            oof_stats = {
                "oof_delta_mean": float(np.mean(y_oof)),
                "oof_delta_positive_fraction": float(np.mean(y_oof > 0.0)),
                "oof_value_cv_spearman": value_spearman(y_oof, cv_pred),
            }
            thresholds = {float(b): budget_threshold(cv_pred, float(b)) for b in budgets}
            for split_name in ["test"]:
                split_df = splits[split_name]
                y = split_df["y"].to_numpy(dtype=int if task_type == CLASSIFICATION else float)
                f0 = f0_pred[split_name]
                scage = aligned_scage_predictions(args.run_name, label, int(seed), split_name, split_df)
                value_features = descriptor_features(split_df["smiles"].astype(str).tolist(), f0, task_type)
                x_value = value_features[VALUE_FEATURES].to_numpy(dtype=np.float32)
                pred_value = value_model.predict(x_value)
                rows.append(evaluate_policy(label, task_type, int(seed), split_name, "Always_F0", 0.0, None, y, f0, scage, pred_value, scale, oof_stats))
                rows.append(evaluate_policy(label, task_type, int(seed), split_name, "Always_SCAGE", 1.0, None, y, f0, scage, pred_value, scale, oof_stats))
                rows.append(evaluate_policy(label, task_type, int(seed), split_name, "TaskMeanGate", np.nan, None, y, f0, scage, pred_value, scale, oof_stats))
                rows.append(evaluate_policy(label, task_type, int(seed), split_name, "Oracle_PositiveDelta", np.nan, None, y, f0, scage, pred_value, scale, oof_stats))
                for budget, thresh in thresholds.items():
                    policy_name = f"Budget_{budget:.2f}"
                    rows.append(evaluate_policy(label, task_type, int(seed), split_name, policy_name, budget, thresh, y, f0, scage, pred_value, scale, oof_stats))
    raw = pd.DataFrame(rows).sort_values(["task", "seed", "policy"]).reset_index(drop=True)
    summary = summarize_results(raw)
    frontier = select_task_frontier(summary)
    return raw, summary, frontier


def main() -> None:
    args = parse_args()
    if args.worker:
        export_scage_prediction_worker(args)
        return
    cfg = load_yaml(args.config)
    split_seed = int(cfg.get("seed", 2027))
    set_seed(split_seed)
    seeds = args.seeds or [int(s) for s in cfg.get("seeds", DEFAULT_SEEDS)]
    tasks = selected_tasks(cfg, set(args.tasks or DEFAULT_TASKS))
    if not tasks:
        raise RuntimeError("No tasks selected")
    ensure_dirs("reports/tables", "artifacts", Path("artifacts") / args.run_name, Path("logs") / args.run_name)
    pred_jobs = export_scage_predictions(args, cfg, tasks, seeds)
    if pred_jobs:
        jobs_df = pd.DataFrame(pred_jobs).sort_values(["task", "seed", "split"]).reset_index(drop=True)
    else:
        jobs_df = pd.DataFrame(columns=["task", "seed", "split", "returncode"])
    jobs_df.to_csv(Path("reports/tables") / f"table_{args.run_name}_prediction_jobs.csv", index=False)
    Path("reports/tables", f"table_{args.run_name}_prediction_jobs.md").write_text(jobs_df.to_markdown(index=False), encoding="utf-8")
    raw, summary, frontier = run_policy(args, cfg, tasks, [int(s) for s in seeds])
    raw_path = Path("reports/tables") / f"table_{args.run_name}.csv"
    raw.to_csv(raw_path, index=False)
    Path("reports/tables", f"table_{args.run_name}.md").write_text(raw.to_markdown(index=False), encoding="utf-8")
    summary.to_csv(Path("reports/tables") / f"table_{args.run_name}_summary.csv", index=False)
    Path("reports/tables", f"table_{args.run_name}_summary.md").write_text(summary.to_markdown(index=False), encoding="utf-8")
    frontier.to_csv(Path("reports/tables") / f"table_{args.run_name}_frontier.csv", index=False)
    Path("reports/tables", f"table_{args.run_name}_frontier.md").write_text(frontier.to_markdown(index=False) if len(frontier) else "No frontier.", encoding="utf-8")
    write_report(args.run_name, raw, summary, frontier, pred_jobs)
    write_json(
        Path("artifacts") / args.run_name / "summary.json",
        {
            "run_name": args.run_name,
            "value_run_name": args.value_run_name,
            "scage_run_name": args.scage_run_name,
            "tasks": [task_label(t) for t in tasks],
            "seeds": [int(s) for s in seeds],
            "prediction_jobs": int(len(pred_jobs)),
            "policy_rows": int(len(raw)),
            "raw_table": str(raw_path),
            "summary_table": str(Path("reports/tables") / f"table_{args.run_name}_summary.csv"),
            "frontier_table": str(Path("reports/tables") / f"table_{args.run_name}_frontier.csv"),
            "report": str(Path("reports") / f"{args.run_name}_analysis.md"),
            "protocol": {
                "router_train": "proper-train OOF value labels",
                "threshold_selection": "OOF predicted-value budget quantiles",
                "test_usage": "evaluation only",
                "cost_unit": "fraction routed to SCAGE after F0",
            },
        },
    )
    display = summary[
        [
            c
            for c in [
                "task",
                "policy",
                "budget_target",
                "cost_fraction_mean",
                "policy_loss_delta_vs_f0_mean",
                "policy_loss_regret_vs_scage_mean",
                "retained_value_fraction_mean",
                "policy_spearman_mean",
                "policy_auroc_mean",
            ]
            if c in summary.columns
        ]
    ]
    print(display.to_markdown(index=False))


if __name__ == "__main__":
    main()
