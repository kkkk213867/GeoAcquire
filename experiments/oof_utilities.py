from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments.geometric_network import (  # noqa: E402
    DistanceMPNN,
    GraphExamples,
    build_graph_cache,
    collate_graphs,
    to_device,
)
from geoacquire.chem import morgan_features, rdkit_descriptor_row  # noqa: E402
from geoacquire.metrics import classification_metrics, regression_metrics  # noqa: E402
from geoacquire.tdc_io import load_task, scaffold_smiles, task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, set_seed, write_json  # noqa: E402


REGRESSION = "regression"
CLASSIFICATION = "classification"
DEFAULT_SEEDS = [2027, 2039, 2053]
VALUE_FEATURES = [
    "f0_pred",
    "f0_margin",
    "mol_wt",
    "logp",
    "tpsa",
    "heavy_atoms",
    "rotatable_bonds",
    "rings",
    "aromatic_rings",
    "hbd",
    "hba",
    "formal_charge",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dev6.yaml")
    p.add_argument("--run-name", default="run_oof_value_f0ecfp_f1dmpnn")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--gpus", nargs="*", type=int, default=None)
    p.add_argument("--max-parallel", type=int, default=None)
    p.add_argument("--smoke-n", type=int, default=None)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--rbf", type=int, default=32)
    p.add_argument("--cutoff", type=float, default=6.0)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--ecfp-radius", type=int, default=2)
    p.add_argument("--ecfp-bits", type=int, default=2048)
    p.add_argument("--lgbm-n-jobs", type=int, default=4)
    p.add_argument("--timeout-s", type=int, default=60)
    p.add_argument("--torch-num-threads", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--task", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def selected_tasks(cfg: dict[str, Any], names: set[str] | None) -> list[dict[str, Any]]:
    tasks = []
    for task in cfg.get("tasks", []):
        label = task_label(task)
        if names and label not in names and str(task.get("name")) not in names:
            continue
        tasks.append(dict(task))
    return tasks


def clean_rows(df: pd.DataFrame, task_type: str, seed: int, sample_n: int | None, smoke_n: int | None) -> pd.DataFrame:
    out = df.dropna(subset=["smiles", "y"]).copy().reset_index(drop=True)
    out["smiles"] = out["smiles"].astype(str)
    if task_type == CLASSIFICATION:
        out["y"] = out["y"].astype(int)
    else:
        out["y"] = pd.to_numeric(out["y"], errors="coerce")
        out = out.dropna(subset=["y"]).reset_index(drop=True)
    limit = smoke_n if smoke_n is not None else sample_n
    if limit and len(out) > int(limit):
        strat = out["y"] if task_type == CLASSIFICATION and out["y"].nunique() > 1 else None
        try:
            out, _ = train_test_split(out, train_size=int(limit), random_state=seed, stratify=strat)
            out = out.sort_index().reset_index(drop=True)
        except Exception:
            out = out.sample(int(limit), random_state=seed).sort_index().reset_index(drop=True)
    out["proper_row_id"] = np.arange(len(out), dtype=int)
    return out


def scaffold_key(smiles: str, row_id: int) -> str:
    scaf = scaffold_smiles(smiles)
    return scaf or f"acyclic_or_invalid_{row_id}_{smiles}"


def make_scaffold_folds(rows: pd.DataFrame, n_folds: int, seed: int) -> list[np.ndarray]:
    groups = rows[["proper_row_id", "smiles"]].copy()
    groups["group"] = [scaffold_key(str(s), int(i)) for s, i in zip(groups["smiles"], groups["proper_row_id"])]
    sizes = groups.groupby("group", sort=False)["proper_row_id"].apply(list).reset_index(name="ids")
    sizes["n"] = sizes["ids"].map(len)
    rng = np.random.default_rng(seed)
    sizes["tie"] = rng.random(len(sizes))
    sizes = sizes.sort_values(["n", "tie"], ascending=[False, True]).reset_index(drop=True)
    k = max(2, min(int(n_folds), len(sizes)))
    fold_ids: list[list[int]] = [[] for _ in range(k)]
    fold_counts = [0 for _ in range(k)]
    for _, row in sizes.iterrows():
        j = int(np.argmin(fold_counts))
        ids = [int(x) for x in row["ids"]]
        fold_ids[j].extend(ids)
        fold_counts[j] += len(ids)
    return [np.asarray(sorted(ids), dtype=int) for ids in fold_ids]


def load_proper_rows(cfg: dict[str, Any], task_spec: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    split_seed = int(cfg.get("seed", 2027))
    task_type = str(task_spec.get("type", REGRESSION))
    split = load_task(
        task_spec,
        cache=cfg.get("tdc_cache", "data/cache/tdc"),
        external_cache=cfg.get("external_cache", "data/cache/external"),
        seed=split_seed,
    )
    sample_n = cfg.get("sample_n")
    return clean_rows(split["train"], task_type, split_seed, sample_n, args.smoke_n)


def fit_predict_f0(
    train_df: pd.DataFrame,
    hold_df: pd.DataFrame,
    task_type: str,
    seed: int,
    args: argparse.Namespace,
    model_params: dict[str, Any],
) -> np.ndarray:
    x_train = morgan_features(train_df["smiles"].astype(str).tolist(), radius=args.ecfp_radius, n_bits=args.ecfp_bits)
    y_train = train_df["y"].to_numpy()
    x_hold = morgan_features(hold_df["smiles"].astype(str).tolist(), radius=args.ecfp_radius, n_bits=args.ecfp_bits)
    params = dict(model_params)
    params.pop("early_stopping_rounds", None)
    if task_type == CLASSIFICATION:
        y_train = y_train.astype(int)
        if len(np.unique(y_train)) < 2:
            return np.full(len(hold_df), float(np.mean(y_train)), dtype=float)
        model = LGBMClassifier(random_state=seed, n_jobs=args.lgbm_n_jobs, verbose=-1, **params)
        model.fit(x_train, y_train, eval_metric="auc")
        return model.predict_proba(x_hold)[:, 1].astype(float)
    model = LGBMRegressor(random_state=seed, n_jobs=args.lgbm_n_jobs, verbose=-1, **params)
    model.fit(x_train, y_train.astype(float), eval_metric="l1")
    return model.predict(x_hold).astype(float)


def loader_for(dataset: Any, indices: np.ndarray, batch_size: int, shuffle: bool, cutoff: float) -> DataLoader:
    subset = torch.utils.data.Subset(dataset, [int(i) for i in indices])
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_graphs(b, cutoff=cutoff),
        num_workers=0,
        drop_last=False,
    )


def eval_primary(model: nn.Module, val_loader: DataLoader, task_type: str, device: torch.device, y_mean: float, y_std: float) -> float:
    model.eval()
    ys: list[float] = []
    preds: list[float] = []
    losses: list[float] = []
    loss_fn = nn.BCEWithLogitsLoss(reduction="none") if task_type == CLASSIFICATION else nn.MSELoss(reduction="none")
    with torch.no_grad():
        for batch in val_loader:
            batch = to_device(batch, device)
            out = model(batch)
            if task_type == CLASSIFICATION:
                target = batch["y"].float()
                loss = loss_fn(out, target)
                pred = torch.sigmoid(out).detach().cpu().numpy()
                ys.extend(target.detach().cpu().numpy().tolist())
                preds.extend(pred.tolist())
                losses.extend(loss.detach().cpu().numpy().tolist())
            else:
                target = (batch["y"].float() - y_mean) / y_std
                loss = loss_fn(out, target)
                pred = (out.detach().cpu().numpy() * y_std) + y_mean
                ys.extend(batch["y"].detach().cpu().numpy().tolist())
                preds.extend(pred.tolist())
                losses.extend(loss.detach().cpu().numpy().tolist())
    if task_type == CLASSIFICATION:
        labels = np.asarray(ys, dtype=int)
        scores = np.asarray(preds, dtype=float)
        if len(np.unique(labels)) == 2:
            return float(roc_auc_score(labels, scores))
        return -float(np.mean(losses)) if losses else -float("inf")
    return -float(mean_absolute_error(np.asarray(ys, dtype=float), np.asarray(preds, dtype=float)))


def predict_f1(
    model: nn.Module,
    examples: GraphExamples,
    indices: np.ndarray,
    task_type: str,
    device: torch.device,
    batch_size: int,
    cutoff: float,
    y_mean: float,
    y_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    pred_loader = loader_for(examples, indices, batch_size, shuffle=False, cutoff=cutoff)
    model.eval()
    y_true: list[float] = []
    y_pred: list[float] = []
    geom_ok: list[float] = []
    smiles: list[str] = []
    status: list[str] = []
    with torch.no_grad():
        for raw_batch in pred_loader:
            batch = to_device(raw_batch, device)
            out = model(batch)
            if task_type == CLASSIFICATION:
                pred = torch.sigmoid(out).detach().cpu().numpy()
            else:
                pred = (out.detach().cpu().numpy() * y_std) + y_mean
            y_true.extend(raw_batch["y"].detach().cpu().numpy().tolist())
            y_pred.extend([float(x) for x in pred])
            geom_ok.extend(raw_batch["geom_ok"].detach().cpu().numpy().tolist())
            smiles.extend([str(x) for x in raw_batch["smiles"]])
            status.extend([str(x) for x in raw_batch["status"]])
    return (
        np.asarray(y_true, dtype=float),
        np.asarray(y_pred, dtype=float),
        np.asarray(geom_ok, dtype=float),
        smiles,
        status,
    )


def fit_predict_f1(
    rows: pd.DataFrame,
    train_idx: np.ndarray,
    hold_idx: np.ndarray,
    task: str,
    task_type: str,
    seed: int,
    fold: int,
    cfg: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], dict[str, Any]]:
    if args.torch_num_threads > 0:
        torch.set_num_threads(int(args.torch_num_threads))
    device = torch.device(f"cuda:{int(args.gpu)}" if torch.cuda.is_available() and int(args.gpu) >= 0 else "cpu")
    split_seed = int(cfg.get("seed", 2027))
    graphs = build_graph_cache(
        rows["smiles"].astype(str).tolist(),
        task,
        "F1",
        cfg,
        split_seed,
        int(args.timeout_s),
    )
    examples = GraphExamples(rows[["smiles", "y"]], graphs, task_type, args.ecfp_radius, args.ecfp_bits)
    train_y = rows.iloc[train_idx]["y"].to_numpy()
    if task_type == CLASSIFICATION and len(np.unique(train_y.astype(int))) < 2:
        const = float(np.mean(train_y.astype(float)))
        y_true = rows.iloc[hold_idx]["y"].to_numpy(dtype=float)
        geom = np.asarray([float(graphs[str(s)].get("geom_ok", 0.0)) for s in rows.iloc[hold_idx]["smiles"].astype(str)], dtype=float)
        status = [str(graphs[str(s)].get("status", "unknown")) for s in rows.iloc[hold_idx]["smiles"].astype(str)]
        return y_true, np.full(len(hold_idx), const, dtype=float), geom, rows.iloc[hold_idx]["smiles"].astype(str).tolist(), status, {"constant_f1": True}
    strat = train_y.astype(int) if task_type == CLASSIFICATION and len(np.unique(train_y.astype(int))) > 1 else None
    val_size = min(max(1, int(round(0.15 * len(train_idx)))), max(1, len(train_idx) - 1))
    try:
        tr_idx, val_idx = train_test_split(train_idx, test_size=val_size, random_state=seed + fold, stratify=strat)
    except Exception:
        tr_idx, val_idx = train_test_split(train_idx, test_size=val_size, random_state=seed + fold)
    tr_y = rows.iloc[tr_idx]["y"].to_numpy(dtype=float)
    y_mean = float(np.mean(tr_y)) if task_type != CLASSIFICATION else 0.0
    y_std = float(np.std(tr_y) + 1.0e-6) if task_type != CLASSIFICATION else 1.0
    train_loader = loader_for(examples, tr_idx, args.batch_size, shuffle=True, cutoff=args.cutoff)
    val_loader = loader_for(examples, val_idx, args.batch_size, shuffle=False, cutoff=args.cutoff)
    model = DistanceMPNN(args.hidden, args.layers, args.rbf, args.cutoff, ecfp_bits=args.ecfp_bits).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss() if task_type == CLASSIFICATION else nn.MSELoss()
    best_state = copy.deepcopy(model.state_dict())
    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        batch_losses = []
        for batch in train_loader:
            batch = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            if task_type == CLASSIFICATION:
                target = batch["y"].float()
            else:
                target = (batch["y"].float() - y_mean) / y_std
            loss = loss_fn(out, target)
            if torch.isfinite(loss):
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                batch_losses.append(float(loss.detach().cpu()))
        score = eval_primary(model, val_loader, task_type, device, y_mean, y_std)
        improved = bool(np.isfinite(score) and score > best_score)
        if improved:
            best_score = score
            best_epoch = epoch
            stale = 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": float(np.mean(batch_losses)) if batch_losses else float("nan"), "valid_score": score, "best_score": best_score})
        if stale >= int(args.patience):
            break
    model.load_state_dict(best_state)
    y_true, y_pred, geom_ok, smiles, status = predict_f1(model, examples, hold_idx, task_type, device, args.batch_size, args.cutoff, y_mean, y_std)
    info = {
        "constant_f1": False,
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "epochs_ran": int(history[-1]["epoch"] if history else 0),
    }
    return y_true, y_pred, geom_ok, smiles, status, info


def brier_loss(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(pred, dtype=float), 1.0e-6, 1.0 - 1.0e-6)
    return (p - np.asarray(y, dtype=float)) ** 2


def bounded_losses(task_type: str, y: np.ndarray, pred: np.ndarray, scale: float) -> np.ndarray:
    if task_type == CLASSIFICATION:
        return brier_loss(y, pred)
    return np.minimum(np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)) / max(scale, 1.0e-8), 1.0)


def zero_one_loss(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return ((np.asarray(pred, dtype=float) >= 0.5).astype(int) != np.asarray(y, dtype=int)).astype(float)


def descriptor_features(smiles: list[str], f0_pred: np.ndarray, task_type: str) -> pd.DataFrame:
    rows = []
    for smi, pred in zip(smiles, f0_pred):
        row = rdkit_descriptor_row(str(smi))
        row["f0_pred"] = float(pred)
        row["f0_margin"] = float(abs(float(pred) - 0.5)) if task_type == CLASSIFICATION else float(abs(float(pred)))
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in VALUE_FEATURES:
        if col not in df:
            df[col] = 0.0
    return df[VALUE_FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)


def metric_row(task_type: str, y: np.ndarray, pred: np.ndarray, prefix: str) -> dict[str, float]:
    metrics = classification_metrics(y.astype(int), pred.astype(float)) if task_type == CLASSIFICATION else regression_metrics(y.astype(float), pred.astype(float))
    return {f"{prefix}_{k}": float(v) for k, v in metrics.items()}


def run_worker(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    split_seed = int(cfg.get("seed", 2027))
    set_seed(int(args.seed))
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
    out_root = Path("data/value_labels") / args.run_name
    job_root = Path("artifacts") / args.run_name / "fold_jobs"
    ensure_dirs(out_root / "fold_predictions", job_root)
    fold_path = out_root / "fold_predictions" / f"{label}_seed_{args.seed}_fold_{args.fold}.csv"
    job_path = job_root / f"{label}_seed_{args.seed}_fold_{args.fold}.json"
    if fold_path.exists() and job_path.exists() and not args.force:
        print(json.dumps(json.loads(job_path.read_text(encoding="utf-8")), sort_keys=True))
        return
    rows = load_proper_rows(cfg, task_spec, args)
    folds = make_scaffold_folds(rows, int(args.folds), split_seed + int(args.seed))
    fold = int(args.fold)
    if fold < 0 or fold >= len(folds):
        raise RuntimeError(f"Fold {fold} out of range for {label}; available {len(folds)}")
    hold_idx = folds[fold]
    train_idx = np.asarray(sorted(set(rows["proper_row_id"].astype(int)) - set(hold_idx.astype(int))), dtype=int)
    train_df = rows.iloc[train_idx].reset_index(drop=True)
    hold_df = rows.iloc[hold_idx].reset_index(drop=True)
    t0 = time.time()
    f0_pred = fit_predict_f0(train_df, hold_df, task_type, int(args.seed), args, dict(cfg.get("model", {})))
    y_true, f1_pred, geom_ok, smiles, status, f1_info = fit_predict_f1(
        rows,
        train_idx,
        hold_idx,
        label,
        task_type,
        int(args.seed),
        fold,
        cfg,
        args,
    )
    y_hold = hold_df["y"].to_numpy(dtype=int if task_type == CLASSIFICATION else float)
    if len(y_true) == len(y_hold) and not np.allclose(y_true.astype(float), y_hold.astype(float)):
        raise RuntimeError(f"Held-out label alignment failed for {label} seed {args.seed} fold {fold}")
    if task_type == CLASSIFICATION:
        scale = 1.0
        f0_loss = bounded_losses(task_type, y_hold, f0_pred, scale)
        f1_loss = bounded_losses(task_type, y_hold, f1_pred, scale)
        f0_zero_one = zero_one_loss(y_hold, f0_pred)
        f1_zero_one = zero_one_loss(y_hold, f1_pred)
    else:
        y_proper = rows["y"].to_numpy(dtype=float)
        scale = float(np.quantile(y_proper, 0.75) - np.quantile(y_proper, 0.25))
        if scale <= 1.0e-8:
            scale = float(np.max(y_proper) - np.min(y_proper) + 1.0e-6)
        f0_loss = bounded_losses(task_type, y_hold, f0_pred, scale)
        f1_loss = bounded_losses(task_type, y_hold, f1_pred, scale)
        f0_zero_one = np.full(len(y_hold), np.nan)
        f1_zero_one = np.full(len(y_hold), np.nan)
    desc = descriptor_features(hold_df["smiles"].astype(str).tolist(), f0_pred, task_type)
    out = hold_df[["proper_row_id", "smiles", "y"]].copy()
    out.insert(0, "task", label)
    out.insert(1, "task_type", task_type)
    out.insert(2, "seed", int(args.seed))
    out.insert(3, "fold", fold)
    out["f0_model"] = "ECFP_LightGBM"
    out["f1_model"] = "DistanceMPNN3D_ECFP"
    out["f0_pred"] = f0_pred
    out["f1_pred"] = f1_pred
    out["f0_loss"] = f0_loss
    out["f1_loss"] = f1_loss
    out["delta_loss"] = f0_loss - f1_loss
    out["delta_positive"] = (out["delta_loss"] > 0).astype(int)
    out["f0_zero_one_loss"] = f0_zero_one
    out["f1_zero_one_loss"] = f1_zero_one
    out["delta_zero_one_loss"] = f0_zero_one - f1_zero_one
    out["regression_iqr_scale"] = scale
    out["geom_ok"] = geom_ok
    out["geom_status"] = status
    out["gpu"] = int(args.gpu)
    out["wall_time_s"] = time.time() - t0
    for col in VALUE_FEATURES:
        out[f"valuefeat_{col}"] = desc[col].to_numpy(dtype=float)
    out.to_csv(fold_path, index=False)
    result = {
        "task": label,
        "task_type": task_type,
        "seed": int(args.seed),
        "fold": fold,
        "n": int(len(out)),
        "train_n": int(len(train_df)),
        "f0_loss_mean": float(np.mean(f0_loss)),
        "f1_loss_mean": float(np.mean(f1_loss)),
        "delta_loss_mean": float(np.mean(f0_loss - f1_loss)),
        "delta_positive_fraction": float(np.mean((f0_loss - f1_loss) > 0)),
        "geom_ok_rate": float(np.mean(geom_ok)) if len(geom_ok) else float("nan"),
        "fold_path": str(fold_path),
        "elapsed_s": time.time() - t0,
        **f1_info,
        **metric_row(task_type, y_hold, f0_pred, "f0"),
        **metric_row(task_type, y_hold, f1_pred, "f1"),
    }
    write_json(job_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))


def run_subprocess(cmd: list[str], env: dict[str, str], log_path: Path) -> dict[str, Any]:
    ensure_dirs(log_path.parent)
    t0 = time.time()
    proc = subprocess.run(cmd, text=True, capture_output=True, env=env, check=False)
    log_path.write_text(
        "\n".join(["CMD: " + " ".join(cmd), f"RETURN_CODE: {proc.returncode}", "STDOUT:", proc.stdout, "STDERR:", proc.stderr]),
        encoding="utf-8",
    )
    task = cmd[cmd.index("--task") + 1]
    seed = int(cmd[cmd.index("--seed") + 1])
    fold = int(cmd[cmd.index("--fold") + 1])
    run_name = cmd[cmd.index("--run-name") + 1]
    if proc.returncode != 0:
        return {
            "task": task,
            "seed": seed,
            "fold": fold,
            "returncode": int(proc.returncode),
            "elapsed_s": time.time() - t0,
            "error": proc.stderr[-3000:],
        }
    job_path = Path("artifacts") / run_name / "fold_jobs" / f"{task}_seed_{seed}_fold_{fold}.json"
    row = json.loads(job_path.read_text(encoding="utf-8"))
    row["returncode"] = 0
    return row


def aggregate_task_seed(label: str, seed: int, run_name: str) -> pd.DataFrame:
    pred_dir = Path("data/value_labels") / run_name / "fold_predictions"
    frames = [pd.read_csv(path) for path in sorted(pred_dir.glob(f"{label}_seed_{seed}_fold_*.csv"))]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).sort_values("proper_row_id").reset_index(drop=True)
    out_path = Path("data/value_labels") / run_name / f"{label}_seed_{seed}_oof.csv"
    df.to_csv(out_path, index=False)
    return df


def value_predictability(df: pd.DataFrame, seed: int, folds: int, lgbm_n_jobs: int) -> dict[str, Any]:
    if df.empty:
        return {}
    task_type = str(df["task_type"].iloc[0])
    x_cols = [f"valuefeat_{c}" for c in VALUE_FEATURES]
    x = df[x_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    y_delta = df["delta_loss"].to_numpy(dtype=float)
    y_pos = df["delta_positive"].to_numpy(dtype=int)
    cv_frame = pd.DataFrame(
        {
            "proper_row_id": np.arange(len(df), dtype=int),
            "smiles": df["smiles"].astype(str).to_numpy(),
            "y": 0.0,
        }
    )
    cv_folds = make_scaffold_folds(cv_frame, min(folds, max(2, len(df) // 20)), seed + 117)
    pred_delta = np.full(len(df), np.nan, dtype=float)
    pred_pos = np.full(len(df), np.nan, dtype=float)
    params = {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 10}
    for hold_idx in cv_folds:
        train_idx = np.asarray(sorted(set(range(len(df))) - set(int(i) for i in hold_idx)), dtype=int)
        if not len(train_idx) or not len(hold_idx):
            continue
        reg = LGBMRegressor(random_state=seed, n_jobs=lgbm_n_jobs, verbose=-1, **params)
        reg.fit(x[train_idx], y_delta[train_idx])
        pred_delta[hold_idx] = reg.predict(x[hold_idx])
        if len(np.unique(y_pos[train_idx])) >= 2:
            clf = LGBMClassifier(random_state=seed, n_jobs=lgbm_n_jobs, verbose=-1, class_weight="balanced", **params)
            clf.fit(x[train_idx], y_pos[train_idx])
            pred_pos[hold_idx] = clf.predict_proba(x[hold_idx])[:, 1]
        else:
            pred_pos[hold_idx] = float(np.mean(y_pos[train_idx]))
    ok = np.isfinite(pred_delta)
    out: dict[str, Any] = {
        "value_target": "delta_brier" if task_type == CLASSIFICATION else "delta_iqr_clipped_abs_error",
        "value_feature_space": "F0-visible RDKit descriptors plus F0 prediction",
        "value_cv_folds": int(len(cv_folds)),
        "value_r2": float(r2_score(y_delta[ok], pred_delta[ok])) if ok.sum() >= 3 else float("nan"),
        "value_mae": float(mean_absolute_error(y_delta[ok], pred_delta[ok])) if ok.sum() >= 3 else float("nan"),
        "value_spearman": float(spearmanr(y_delta[ok], pred_delta[ok]).correlation) if ok.sum() >= 3 else float("nan"),
    }
    if not np.isfinite(out["value_spearman"]):
        out["value_spearman"] = float("nan")
    pos_ok = np.isfinite(pred_pos)
    if pos_ok.sum() >= 3 and len(np.unique(y_pos[pos_ok])) == 2:
        out["value_positive_auroc"] = float(roc_auc_score(y_pos[pos_ok], pred_pos[pos_ok]))
    else:
        out["value_positive_auroc"] = float("nan")
    if ok.sum() >= 4:
        threshold = float(np.nanquantile(pred_delta[ok], 0.75))
        top = ok & (pred_delta >= threshold)
        out["top_quartile_actual_delta_mean"] = float(np.mean(y_delta[top])) if top.sum() else float("nan")
        out["overall_actual_delta_mean"] = float(np.mean(y_delta[ok]))
        out["top_quartile_enrichment"] = float(out["top_quartile_actual_delta_mean"] - out["overall_actual_delta_mean"])
    return out


def summarize_labels(label: str, seed: int, df: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    if df.empty:
        return {"task": label, "seed": seed, "n": 0}
    task_type = str(df["task_type"].iloc[0])
    delta = df["delta_loss"].to_numpy(dtype=float)
    summary: dict[str, Any] = {
        "task": label,
        "task_type": task_type,
        "seed": int(seed),
        "n": int(len(df)),
        "folds_completed": int(df["fold"].nunique()),
        "f0_loss_mean": float(df["f0_loss"].mean()),
        "f1_loss_mean": float(df["f1_loss"].mean()),
        "delta_loss_mean": float(np.mean(delta)),
        "delta_loss_std": float(np.std(delta)),
        "delta_loss_q10": float(np.quantile(delta, 0.10)),
        "delta_loss_q50": float(np.quantile(delta, 0.50)),
        "delta_loss_q90": float(np.quantile(delta, 0.90)),
        "delta_loss_iqr": float(np.quantile(delta, 0.75) - np.quantile(delta, 0.25)),
        "delta_positive_fraction": float(np.mean(delta > 0)),
        "delta_negative_fraction": float(np.mean(delta < 0)),
        "geom_ok_rate": float(df["geom_ok"].mean()),
        "mean_wall_time_s_per_fold_row_repeated": float(df["wall_time_s"].mean()),
    }
    y = df["y"].to_numpy(dtype=int if task_type == CLASSIFICATION else float)
    summary.update(metric_row(task_type, y, df["f0_pred"].to_numpy(dtype=float), "f0_oof"))
    summary.update(metric_row(task_type, y, df["f1_pred"].to_numpy(dtype=float), "f1_oof"))
    summary.update(value_predictability(df, int(seed), int(args.folds), int(args.lgbm_n_jobs)))
    return summary


def write_report(run_name: str, summary_df: pd.DataFrame, job_df: pd.DataFrame, args: argparse.Namespace) -> None:
    report_path = Path("reports") / f"{run_name}_analysis.md"
    display_cols = [
        "task",
        "seed",
        "n",
        "folds_completed",
        "delta_loss_mean",
        "delta_loss_iqr",
        "delta_positive_fraction",
        "f0_loss_mean",
        "f1_loss_mean",
        "geom_ok_rate",
        "value_r2",
        "value_spearman",
        "value_positive_auroc",
        "top_quartile_enrichment",
    ]
    present = [c for c in display_cols if c in summary_df.columns]
    complete_jobs = int((job_df.get("returncode", 0) == 0).sum()) if len(job_df) else 0
    total_jobs = int(len(job_df))
    positive_tasks = int(summary_df.groupby("task")["delta_loss_mean"].mean().gt(0).sum()) if len(summary_df) else 0
    predictable_tasks = int(summary_df.groupby("task")["value_spearman"].mean().gt(0.1).sum()) if len(summary_df) and "value_spearman" in summary_df else 0
    lines = [
        "# cached OOF Geometry Value Labels",
        "",
        "## Protocol",
        "",
        "- Scope: proper-training split only; official valid/test are not used for value labels.",
        "- Fold unit: greedy Murcko-scaffold groups.",
        "- F0 expert: ECFP LightGBM.",
        "- F1 expert: DistanceMPNN single-conformer geometry with ECFP fusion.",
        "- Value target: F0 bounded loss minus F1 bounded loss; positive means buying F1 helped the held-out molecule.",
        "- Value predictor audit: cross-validated LightGBM using only F0-visible RDKit descriptors and F0 prediction.",
        "",
        "## Summary",
        "",
        summary_df[present].to_markdown(index=False) if len(summary_df) else "No completed OOF labels.",
        "",
        "## Key Findings",
        "",
        f"1. Completed fold jobs: {complete_jobs}/{total_jobs}.",
        f"2. Mean OOF geometry value is positive on {positive_tasks}/{summary_df['task'].nunique() if len(summary_df) else 0} tasks.",
        f"3. F0-visible value features show positive Spearman above 0.1 on {predictable_tasks}/{summary_df['task'].nunique() if len(summary_df) else 0} tasks.",
        "4. Negative or weak-predictability tasks should be routed conservatively in cached instead of forcing geometry acquisition.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def manager(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    split_seed = int(cfg.get("seed", 2027))
    seeds = args.seeds or [int(s) for s in cfg.get("seeds", DEFAULT_SEEDS)]
    tasks = selected_tasks(cfg, set(args.tasks or []))
    if not tasks:
        raise RuntimeError("No tasks selected")
    gpu_ids = args.gpus
    if gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else [-1]
    if not gpu_ids:
        gpu_ids = [-1]
    max_parallel = args.max_parallel or len(gpu_ids)
    max_parallel = max(1, min(int(max_parallel), len(gpu_ids)))
    ensure_dirs(Path("artifacts") / args.run_name, Path("logs") / args.run_name, Path("data/value_labels") / args.run_name, "reports/tables")
    jobs: list[dict[str, Any]] = []
    prepare_rows = []
    for task in tasks:
        label = task_label(task)
        rows = load_proper_rows(cfg, task, args)
        folds = make_scaffold_folds(rows, int(args.folds), split_seed + min(seeds))
        graphs = build_graph_cache(rows["smiles"].astype(str).tolist(), label, "F1", cfg, split_seed, int(args.timeout_s))
        counts = Counter(str(g.get("status", "unknown")) for g in graphs.values())
        prepare_rows.append({"task": label, "n": int(len(rows)), "folds": int(len(folds)), "graph_status": dict(counts)})
        for seed in seeds:
            seed_folds = make_scaffold_folds(rows, int(args.folds), split_seed + int(seed))
            for fold in range(len(seed_folds)):
                jobs.append({"task": label, "seed": int(seed), "fold": int(fold)})
    write_json(Path("artifacts") / args.run_name / "prepare_summary.json", {"tasks": prepare_rows})
    pending = deque(jobs)
    available = deque(gpu_ids[:max_parallel])
    rows_done: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_parallel) as ex:
        running = {}
        while pending or running:
            while pending and available:
                gpu = available.popleft()
                job = pending.popleft()
                cmd = [
                    sys.executable,
                    "experiments/oof_utilities.py",
                    "--worker",
                    "--config",
                    args.config,
                    "--run-name",
                    args.run_name,
                    "--task",
                    job["task"],
                    "--seed",
                    str(job["seed"]),
                    "--fold",
                    str(job["fold"]),
                    "--folds",
                    str(args.folds),
                    "--gpu",
                    str(gpu),
                    "--epochs",
                    str(args.epochs),
                    "--patience",
                    str(args.patience),
                    "--batch-size",
                    str(args.batch_size),
                    "--hidden",
                    str(args.hidden),
                    "--layers",
                    str(args.layers),
                    "--rbf",
                    str(args.rbf),
                    "--cutoff",
                    str(args.cutoff),
                    "--lr",
                    str(args.lr),
                    "--weight-decay",
                    str(args.weight_decay),
                    "--ecfp-radius",
                    str(args.ecfp_radius),
                    "--ecfp-bits",
                    str(args.ecfp_bits),
                    "--lgbm-n-jobs",
                    str(args.lgbm_n_jobs),
                    "--timeout-s",
                    str(args.timeout_s),
                    "--torch-num-threads",
                    str(args.torch_num_threads),
                ]
                if args.smoke_n is not None:
                    cmd.extend(["--smoke-n", str(args.smoke_n)])
                if args.force:
                    cmd.append("--force")
                env = os.environ.copy()
                env["PYTHONPATH"] = f"{SRC}:{env.get('PYTHONPATH', '')}"
                for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RDKIT_NUM_THREADS"]:
                    env[key] = "1"
                log_path = Path("logs") / args.run_name / f"{job['task']}_seed_{job['seed']}_fold_{job['fold']}.log"
                fut = ex.submit(run_subprocess, cmd, env, log_path)
                running[fut] = gpu
            done, _ = wait(running.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                gpu = running.pop(fut)
                available.append(gpu)
                rows_done.append(fut.result())
                pd.DataFrame(rows_done).to_csv(Path("reports/tables") / f"table_{args.run_name}_fold_jobs.partial.csv", index=False)
    job_df = pd.DataFrame(rows_done).sort_values(["task", "seed", "fold"]).reset_index(drop=True)
    job_df.to_csv(Path("reports/tables") / f"table_{args.run_name}_fold_jobs.csv", index=False)
    Path("reports/tables", f"table_{args.run_name}_fold_jobs.md").write_text(job_df.to_markdown(index=False), encoding="utf-8")
    summary_rows = []
    for task in tasks:
        label = task_label(task)
        for seed in seeds:
            df = aggregate_task_seed(label, int(seed), args.run_name)
            if len(df):
                summary_rows.append(summarize_labels(label, int(seed), df, args))
    summary_df = pd.DataFrame(summary_rows).sort_values(["task", "seed"]).reset_index(drop=True) if summary_rows else pd.DataFrame()
    summary_path = Path("reports/tables") / f"table_{args.run_name}_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    Path("reports/tables", f"table_{args.run_name}_summary.md").write_text(summary_df.to_markdown(index=False) if len(summary_df) else "No summary.", encoding="utf-8")
    task_summary = pd.DataFrame()
    if len(summary_df):
        metric_cols = [c for c in summary_df.columns if c not in {"task", "task_type", "seed"} and pd.api.types.is_numeric_dtype(summary_df[c])]
        task_summary = summary_df.groupby(["task", "task_type"], dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
        task_summary.columns = ["_".join([str(x) for x in c if str(x)]) if isinstance(c, tuple) else str(c) for c in task_summary.columns]
    task_summary.to_csv(Path("reports/tables") / f"table_{args.run_name}_task_summary.csv", index=False)
    Path("reports/tables", f"table_{args.run_name}_task_summary.md").write_text(task_summary.to_markdown(index=False) if len(task_summary) else "No task summary.", encoding="utf-8")
    write_report(args.run_name, summary_df, job_df, args)
    write_json(
        Path("artifacts") / args.run_name / "summary.json",
        {
            "run_name": args.run_name,
            "config": args.config,
            "completed_fold_jobs": int((job_df.get("returncode", 0) == 0).sum()) if len(job_df) else 0,
            "total_fold_jobs": int(len(job_df)),
            "tasks": [task_label(t) for t in tasks],
            "seeds": [int(s) for s in seeds],
            "summary_table": str(summary_path),
            "report": str(Path("reports") / f"{args.run_name}_analysis.md"),
            "protocol": {
                "proper_split": "train",
                "fold_unit": "Murcko scaffold greedy groups",
                "f0": "ECFP LightGBM",
                "f1": "DistanceMPNN F1 single conformer with ECFP fusion",
                "classification_value_loss": "Brier",
                "regression_value_loss": "IQR-normalized clipped absolute error",
            },
        },
    )
    print(summary_df.to_markdown(index=False) if len(summary_df) else "No summary.")


def main() -> None:
    args = parse_args()
    if args.worker:
        run_worker(args)
    else:
        manager(args)


if __name__ == "__main__":
    main()
