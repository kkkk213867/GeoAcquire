"""Shared routing mathematics, extracted without numerical changes."""
from __future__ import annotations
import argparse
import math
from typing import Any
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from geoacquire.chem import rdkit_descriptor_row
from geoacquire.metrics import classification_metrics, regression_metrics
from geoacquire.tdc_io import scaffold_smiles

REGRESSION = "regression"
CLASSIFICATION = "classification"
VALUE_FEATURES = ["f0_pred", "f0_margin", "mol_wt", "logp", "tpsa", "heavy_atoms",
                  "rotatable_bonds", "rings", "aromatic_rings", "hbd", "hba", "formal_charge"]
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


def brier_loss(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(pred, dtype=float), 1.0e-6, 1.0 - 1.0e-6)
    return (p - np.asarray(y, dtype=float)) ** 2


def bounded_losses(task_type: str, y: np.ndarray, pred: np.ndarray, scale: float) -> np.ndarray:
    if task_type == CLASSIFICATION:
        return brier_loss(y, pred)
    return np.minimum(np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)) / max(scale, 1.0e-8), 1.0)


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


def primary_metrics(task_type: str, y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return classification_metrics(y.astype(int), pred.astype(float)) if task_type == CLASSIFICATION else regression_metrics(y.astype(float), pred.astype(float))


def empirical_bernstein_ucb(values: np.ndarray, alpha: float, width: float = 2.0) -> tuple[float, float, float]:
    """Return mean, variance, and an empirical-Bernstein upper bound."""
    arr = np.asarray(values, dtype=float)
    n = int(len(arr))
    if n <= 0:
        return float("nan"), float("nan"), float("inf")
    mean = float(np.mean(arr))
    if n <= 1:
        return mean, 0.0, float("inf")
    var = float(np.var(arr, ddof=1))
    alpha = max(min(float(alpha), 1.0 - 1e-12), 1e-12)
    log_term = math.log(3.0 / alpha)
    ucb = mean + math.sqrt(max(0.0, 2.0 * var * log_term / n)) + 3.0 * float(width) * log_term / n
    return mean, var, float(ucb)
