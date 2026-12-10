#!/usr/bin/env python3
"""Matched acquisition strategies using frozen expert predictions.

Thresholds use proper-training OOF scores. Validation selects the acquisition
policy. The reference expert checkpoints were also selected using validation,
so reference measurements are empirical rather than independently calibrated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in [ROOT, SRC]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from geoacquire.routing import (  # noqa: E402
    CLASSIFICATION,
    VALUE_FEATURES,
    bounded_losses,
    descriptor_features,
)
from geoacquire.routing import (  # noqa: E402
    budget_threshold,
    cv_value_predictions,
    fit_value_model,
    value_spearman,
)
from geoacquire.routing import primary_metrics  # noqa: E402
from geoacquire.routing import empirical_bernstein_ucb  # noqa: E402
from geoacquire.tdc_io import task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, write_json  # noqa: E402


DEFAULT_SEEDS = [2027, 2039, 2053, 2063, 2081]
DEFAULT_EPSILONS = [0.05, 0.10]
DEFAULT_BUDGETS = [
    0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12,
    0.15, 0.18, 0.20, 0.22, 0.24, 0.25, 0.26, 0.28, 0.30,
    0.32, 0.34, 0.35, 0.36, 0.38, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
]

METHODS = {
    "Random_Acquisition_EB_LTT": ("random", "eb_fixed_sequence"),
    "Uncertainty_Acquisition_EB_LTT": ("uncertainty", "eb_fixed_sequence"),
    "AFA_Greedy_EB_LTT": ("afa_greedy", "eb_fixed_sequence"),
    "Vanilla_LTT": ("geo_value", "hoeffding_fixed_sequence"),
    "GeoAcquire_Full": ("geo_value", "eb_fixed_sequence"),
    "GeoAcquire_wo_EB_LTT": ("geo_value", "naive_empirical"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tdc22.yaml")
    parser.add_argument("--run-name", default="acquisition_baselines")
    parser.add_argument("--policy-run-name", default="tdc22_predictions")
    parser.add_argument("--value-run-name", default="tdc22_oof")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--budgets", nargs="*", type=float, default=None)
    parser.add_argument("--epsilons", nargs="*", type=float, default=None)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--lgbm-n-jobs", type=int, default=3)
    parser.add_argument("--value-trees", type=int, default=400)
    parser.add_argument("--value-learning-rate", type=float, default=0.03)
    parser.add_argument("--value-num-leaves", type=int, default=31)
    parser.add_argument("--value-min-child-samples", type=int, default=10)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def read_prediction(run_name: str, backend: str, label: str, seed: int, split: str) -> pd.DataFrame:
    path = Path("artifacts") / run_name / f"{backend}_predictions" / f"{label}_seed_{seed}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    required = {"smiles", "y_true", "y_pred"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"Missing columns in {path}: {sorted(required - set(frame.columns))}")
    return frame


def read_oof(run_name: str, label: str, seed: int) -> pd.DataFrame:
    path = Path("data/value_labels") / run_name / f"{label}_seed_{seed}_oof.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def assert_aligned(reference: pd.DataFrame, other: pd.DataFrame, name: str) -> None:
    if len(reference) != len(other):
        raise RuntimeError(f"Length mismatch for {name}: {len(reference)} != {len(other)}")
    if not reference["smiles"].astype(str).reset_index(drop=True).equals(
        other["smiles"].astype(str).reset_index(drop=True)
    ):
        raise RuntimeError(f"SMILES mismatch for {name}")


def aligned_split(run_name: str, label: str, seed: int, split: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    f0 = read_prediction(run_name, "f0", label, seed, split)
    scage = read_prediction(run_name, "scage", label, seed, split)
    assert_aligned(f0, scage, f"{label}/{seed}/{split}/F0-SCAGE")
    y0 = pd.to_numeric(f0["y_true"], errors="coerce").to_numpy(dtype=float)
    y1 = pd.to_numeric(scage["y_true"], errors="coerce").to_numpy(dtype=float)
    if not np.allclose(y0, y1, rtol=1e-5, atol=1e-5, equal_nan=True):
        raise RuntimeError(f"Target mismatch for {label}/{seed}/{split}")
    frame = pd.DataFrame({"smiles": f0["smiles"].astype(str), "y": y0})
    return (
        frame,
        pd.to_numeric(f0["y_pred"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(scage["y_pred"], errors="coerce").to_numpy(dtype=float),
    )


def regression_scale(oof: pd.DataFrame) -> float:
    values = pd.to_numeric(oof.get("regression_iqr_scale"), errors="coerce")
    values = values[np.isfinite(values) & (values > 0)]
    if len(values):
        return float(values.iloc[0])
    y = pd.to_numeric(oof["y"], errors="coerce").to_numpy(dtype=float)
    return float(max(np.quantile(y, 0.75) - np.quantile(y, 0.25), 1e-6))


def normalized_entropy(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), 1e-8, 1.0 - 1e-8)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / math.log(2.0)


def ensemble_std_oof(value_run: str, label: str, seeds: list[int], reference: pd.DataFrame) -> np.ndarray:
    columns = []
    for member_seed in seeds:
        frame = read_oof(value_run, label, member_seed)
        if "proper_row_id" in reference and "proper_row_id" in frame:
            if not reference["proper_row_id"].reset_index(drop=True).equals(frame["proper_row_id"].reset_index(drop=True)):
                raise RuntimeError(f"OOF row-id mismatch for {label}/{member_seed}")
        assert_aligned(reference, frame, f"{label}/{member_seed}/OOF ensemble")
        columns.append(pd.to_numeric(frame["f0_pred"], errors="coerce").to_numpy(dtype=float))
    return np.nanstd(np.column_stack(columns), axis=1)


def ensemble_std_split(policy_run: str, label: str, seeds: list[int], split: str, reference: pd.DataFrame) -> np.ndarray:
    columns = []
    for member_seed in seeds:
        frame = read_prediction(policy_run, "f0", label, member_seed, split)
        assert_aligned(reference, frame, f"{label}/{member_seed}/{split}/F0 ensemble")
        columns.append(pd.to_numeric(frame["y_pred"], errors="coerce").to_numpy(dtype=float))
    return np.nanstd(np.column_stack(columns), axis=1)


def stable_random_score(label: str, seed: int, smiles: pd.Series) -> np.ndarray:
    values = []
    for smi in smiles.astype(str):
        payload = f"GeoAcquire|random-acquisition|{label}|{seed}|{smi}".encode("utf-8")
        number = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        values.append(number / float(2**64 - 1))
    return np.asarray(values, dtype=float)


def acquisition_cost_proxy(features: pd.DataFrame, heavy_scale: float, rot_scale: float) -> np.ndarray:
    heavy = pd.to_numeric(features["heavy_atoms"], errors="coerce").fillna(heavy_scale).to_numpy(dtype=float)
    rot = pd.to_numeric(features["rotatable_bonds"], errors="coerce").fillna(rot_scale).to_numpy(dtype=float)
    return 1.0 + np.maximum(heavy, 0.0) / heavy_scale + np.maximum(rot, 0.0) / rot_scale


def prepare_scores(
    label: str,
    task_type: str,
    seed: int,
    seeds: list[int],
    oof: pd.DataFrame,
    split_frames: dict[str, pd.DataFrame],
    split_f0: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict[str, float]]:
    feature_cols = [f"valuefeat_{name}" for name in VALUE_FEATURES]
    missing = [name for name in feature_cols if name not in oof.columns]
    if missing:
        raise RuntimeError(f"Missing OOF value features for {label}/{seed}: {missing}")
    x_oof = (
        oof[feature_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    delta = pd.to_numeric(oof["delta_loss"], errors="coerce").to_numpy(dtype=float)
    geo_oof = cv_value_predictions(oof, args, seed)
    value_model = fit_value_model(x_oof, delta, seed + 707, args)

    oof_features = oof[[f"valuefeat_{name}" for name in VALUE_FEATURES]].copy()
    oof_features.columns = VALUE_FEATURES
    if task_type == CLASSIFICATION:
        uncertainty_oof = normalized_entropy(pd.to_numeric(oof["f0_pred"], errors="coerce").to_numpy(dtype=float))
    else:
        uncertainty_oof = ensemble_std_oof(args.value_run_name, label, seeds, oof)

    heavy_scale = float(max(pd.to_numeric(oof_features["heavy_atoms"], errors="coerce").median(), 1.0))
    rot_scale = float(max(pd.to_numeric(oof_features["rotatable_bonds"], errors="coerce").median(), 1.0))
    afa_oof = uncertainty_oof / acquisition_cost_proxy(oof_features, heavy_scale, rot_scale)
    random_oof = stable_random_score(label, seed, oof["smiles"])
    oof_scores = {
        "geo_value": geo_oof,
        "uncertainty": uncertainty_oof,
        "afa_greedy": afa_oof,
        "random": random_oof,
    }

    split_scores: dict[str, dict[str, np.ndarray]] = {}
    for split, frame in split_frames.items():
        features = descriptor_features(frame["smiles"].astype(str).tolist(), split_f0[split], task_type)
        geo = value_model.predict(features[VALUE_FEATURES].to_numpy(dtype=np.float32))
        if task_type == CLASSIFICATION:
            uncertainty = normalized_entropy(split_f0[split])
        else:
            uncertainty = ensemble_std_split(args.policy_run_name, label, seeds, split, frame)
        afa = uncertainty / acquisition_cost_proxy(features, heavy_scale, rot_scale)
        split_scores[split] = {
            "geo_value": np.asarray(geo, dtype=float),
            "uncertainty": np.asarray(uncertainty, dtype=float),
            "afa_greedy": np.asarray(afa, dtype=float),
            "random": stable_random_score(label, seed, frame["smiles"]),
        }
    diagnostics = {
        "oof_value_spearman": value_spearman(delta, geo_oof),
        "oof_n": int(len(oof)),
        "oof_delta_mean": float(np.mean(delta)),
    }
    return oof_scores, split_scores, diagnostics


def make_candidates(
    family: str,
    oof_score: np.ndarray,
    score: np.ndarray,
    frame: pd.DataFrame,
    f0_pred: np.ndarray,
    scage_pred: np.ndarray,
    task_type: str,
    scale: float,
    budgets: list[float],
) -> list[dict[str, Any]]:
    y = frame["y"].to_numpy(dtype=int if task_type == CLASSIFICATION else float)
    f0_loss = bounded_losses(task_type, y, f0_pred, scale)
    scage_loss = bounded_losses(task_type, y, scage_pred, scale)
    candidates: list[dict[str, Any]] = []

    def append(policy: str, budget: float, route: np.ndarray, threshold: float) -> None:
        pred = np.where(route, scage_pred, f0_pred)
        candidates.append(
            {
                "policy": policy,
                "family": family,
                "budget_target": float(budget),
                "threshold_from_oof": float(threshold),
                "route": np.asarray(route, dtype=bool),
                "pred": np.asarray(pred, dtype=float),
                "loss": bounded_losses(task_type, y, pred, scale),
                "reference_loss": scage_loss,
                "f0_loss": f0_loss,
                "cost": float(np.mean(route)),
            }
        )

    append("Always_F0", 0.0, np.zeros(len(frame), dtype=bool), float("inf"))
    for budget in sorted(set(float(x) for x in budgets if 0.0 < float(x) < 1.0)):
        threshold = budget_threshold(oof_score, budget)
        append(f"Budget_{budget:.2f}", budget, score >= threshold, threshold)
    append("Always_SCAGE", 1.0, np.ones(len(frame), dtype=bool), -float("inf"))
    return candidates


def certify(
    candidates: list[dict[str, Any]],
    epsilon: float,
    delta: float,
    calibrator: str,
) -> tuple[int, pd.DataFrame]:
    rows = []
    passed = []
    for index, candidate in enumerate(candidates):
        diff = np.asarray(candidate["loss"]) - np.asarray(candidate["reference_loss"])
        mean = float(np.mean(diff))
        variance = float(np.var(diff, ddof=1)) if len(diff) > 1 else 0.0
        if candidate["policy"] == "Always_SCAGE":
            eb_ucb = 0.0
            hoeffding_ucb = 0.0
        else:
            _, _, eb_ucb = empirical_bernstein_ucb(diff, delta, width=2.0)
            hoeffding_ucb = mean + 2.0 * math.sqrt(math.log(1.0 / delta) / (2.0 * len(diff)))
        rows.append(
            {
                "candidate_index": index,
                "policy": candidate["policy"],
                "budget_target": candidate["budget_target"],
                "cost_fraction_cal": candidate["cost"],
                "cal_excess_loss_mean": mean,
                "cal_excess_loss_var": variance,
                "eb_ucb": eb_ucb,
                "hoeffding_ucb": hoeffding_ucb,
            }
        )
        if calibrator == "naive_empirical":
            passed.append(mean <= epsilon)
        elif calibrator == "eb_fixed_sequence":
            passed.append(eb_ucb <= epsilon)
        elif calibrator == "hoeffding_fixed_sequence":
            passed.append(hoeffding_ucb <= epsilon)
        else:
            raise ValueError(calibrator)

    certified = np.zeros(len(candidates), dtype=bool)
    if calibrator == "naive_empirical":
        certified[:] = np.asarray(passed, dtype=bool)
    else:
        # The order is prespecified by target budget, from Always-SCAGE toward F0.
        order = sorted(range(len(candidates)), key=lambda i: candidates[i]["budget_target"], reverse=True)
        for index in order:
            if passed[index]:
                certified[index] = True
            else:
                break
    eligible = np.flatnonzero(certified)
    if len(eligible) == 0:
        selected = int(np.argmax([candidate["budget_target"] for candidate in candidates]))
    else:
        selected = int(min(eligible, key=lambda i: candidates[int(i)]["budget_target"]))
    detail = pd.DataFrame(rows)
    detail["calibrator"] = calibrator
    detail["epsilon"] = epsilon
    detail["delta"] = delta
    detail["certified"] = certified
    detail["selected"] = detail["candidate_index"].eq(selected)
    return selected, detail


def evaluate(
    label: str,
    task_type: str,
    seed: int,
    epsilon: float,
    delta: float,
    method: str,
    family: str,
    calibrator: str,
    selected: int,
    cal_candidates: list[dict[str, Any]],
    test_candidates: list[dict[str, Any]],
    test_frame: pd.DataFrame,
    detail: pd.DataFrame,
    diagnostics: dict[str, float],
) -> dict[str, Any]:
    cal = cal_candidates[selected]
    test = test_candidates[selected]
    y = test_frame["y"].to_numpy(dtype=int if task_type == CLASSIFICATION else float)
    f0_pred = test_candidates[0]["pred"]
    scage_pred = test_candidates[-1]["pred"]
    policy_metric = primary_metrics(task_type, y, test["pred"])
    f0_metric = primary_metrics(task_type, y, f0_pred)
    scage_metric = primary_metrics(task_type, y, scage_pred)
    metric_name = "auroc" if task_type == CLASSIFICATION else "spearman"
    excess = np.asarray(test["loss"]) - np.asarray(test["reference_loss"])
    selected_detail = detail[detail["selected"]].iloc[0]
    return {
        "task": label,
        "task_type": task_type,
        "seed": seed,
        "epsilon": epsilon,
        "delta": delta,
        "method": method,
        "acquisition_family": family,
        "risk_calibrator": calibrator,
        "selected_policy": test["policy"],
        "selected_budget_target": test["budget_target"],
        "cal_cost_fraction": cal["cost"],
        "test_cost_fraction": test["cost"],
        "cost_saving": 1.0 - test["cost"],
        "cal_excess_loss": selected_detail["cal_excess_loss_mean"],
        "cal_eb_ucb": selected_detail["eb_ucb"],
        "cal_hoeffding_ucb": selected_detail["hoeffding_ucb"],
        "test_excess_loss": float(np.mean(excess)),
        "violation": bool(float(np.mean(excess)) > epsilon),
        "primary_metric": metric_name,
        "policy_primary": float(policy_metric.get(metric_name, np.nan)),
        "f0_primary": float(f0_metric.get(metric_name, np.nan)),
        "scage_primary": float(scage_metric.get(metric_name, np.nan)),
        "primary_metric_regret": float(scage_metric.get(metric_name, np.nan) - policy_metric.get(metric_name, np.nan)),
        "loss_delta_vs_f0": float(np.mean(test["f0_loss"]) - np.mean(test["loss"])),
        "cal_n": len(cal["loss"]),
        "test_n": len(test["loss"]),
        "certified_candidate_count": int(detail["certified"].sum()),
        **diagnostics,
    }


def run_one(label: str, task_type: str, seed: int, args_dict: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    args = argparse.Namespace(**args_dict)
    seeds = [int(x) for x in args.seeds]
    budgets = [float(x) for x in args.budgets]
    oof = read_oof(args.value_run_name, label, seed)
    scale = 1.0 if task_type == CLASSIFICATION else regression_scale(oof)
    split_frames: dict[str, pd.DataFrame] = {}
    split_f0: dict[str, np.ndarray] = {}
    split_scage: dict[str, np.ndarray] = {}
    for split in ["valid", "test"]:
        frame, f0, scage = aligned_split(args.policy_run_name, label, seed, split)
        split_frames[split], split_f0[split], split_scage[split] = frame, f0, scage
    oof_scores, split_scores, diagnostics = prepare_scores(
        label, task_type, seed, seeds, oof, split_frames, split_f0, args
    )
    candidate_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for family in sorted(set(family for family, _ in METHODS.values())):
        for split in ["valid", "test"]:
            candidate_cache[(family, split)] = make_candidates(
                family,
                oof_scores[family],
                split_scores[split][family],
                split_frames[split],
                split_f0[split],
                split_scage[split],
                task_type,
                scale,
                budgets,
            )

    rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for method, (family, calibrator) in METHODS.items():
        cal_candidates = candidate_cache[(family, "valid")]
        test_candidates = candidate_cache[(family, "test")]
        for epsilon in args.epsilons:
            selected, detail = certify(cal_candidates, float(epsilon), float(args.delta), calibrator)
            detail.insert(0, "task", label)
            detail.insert(1, "task_type", task_type)
            detail.insert(2, "seed", seed)
            detail.insert(3, "method", method)
            detail.insert(4, "acquisition_family", family)
            detail_rows.extend(detail.to_dict("records"))
            rows.append(
                evaluate(
                    label,
                    task_type,
                    seed,
                    float(epsilon),
                    float(args.delta),
                    method,
                    family,
                    calibrator,
                    selected,
                    cal_candidates,
                    test_candidates,
                    split_frames["test"],
                    detail,
                    diagnostics,
                )
            )
    return rows, detail_rows


def summarize_by_seed(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = ["cost_saving", "test_excess_loss", "violation", "primary_metric_regret", "loss_delta_vs_f0"]
    return (
        raw.groupby(["method", "acquisition_family", "risk_calibrator", "epsilon", "seed"], dropna=False)
        .agg(**{name: (name, "mean") for name in metrics}, tasks=("task", "nunique"))
        .reset_index()
        .sort_values(["epsilon", "method", "seed"])
        .reset_index(drop=True)
    )


def summarize_main(seed_summary: pd.DataFrame) -> pd.DataFrame:
    metrics = ["cost_saving", "test_excess_loss", "violation", "primary_metric_regret", "loss_delta_vs_f0"]
    grouped = seed_summary.groupby(["method", "acquisition_family", "risk_calibrator", "epsilon"], dropna=False)
    rows = []
    for keys, group in grouped:
        row = dict(zip(["method", "acquisition_family", "risk_calibrator", "epsilon"], keys))
        row["seeds"] = int(group["seed"].nunique())
        row["tasks"] = int(group["tasks"].max())
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["epsilon", "method"]).reset_index(drop=True)


def summarize_tasks(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = ["cost_saving", "test_excess_loss", "violation", "primary_metric_regret", "loss_delta_vs_f0"]
    grouped = raw.groupby(["task", "task_type", "method", "epsilon"], dropna=False)
    rows = []
    for keys, group in grouped:
        row = dict(zip(["task", "task_type", "method", "epsilon"], keys))
        row["seeds"] = int(group["seed"].nunique())
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["task", "epsilon", "method"]).reset_index(drop=True)


def write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    path.with_suffix(".md").write_text(frame.to_markdown(index=False) + "\n", encoding="utf-8")


def fmt(mean: float, std: float) -> str:
    return f"{mean:.4f} +/- {std:.4f}"


def write_report(args: argparse.Namespace, main: pd.DataFrame) -> Path:
    display = main.copy()
    for metric in ["cost_saving", "test_excess_loss", "violation", "primary_metric_regret", "loss_delta_vs_f0"]:
        display[metric] = [fmt(m, s) for m, s in zip(display[f"{metric}_mean"], display[f"{metric}_std"])]
    display = display[[
        "method", "acquisition_family", "risk_calibrator", "epsilon", "seeds", "tasks",
        "cost_saving", "test_excess_loss", "violation", "primary_metric_regret", "loss_delta_vs_f0",
    ]]
    lines = [
        "# cached Same-Risk Acquisition Benchmark and Ablation",
        "",
        "## Protocol",
        "",
        "- Dataset: all 22 TDC22 tasks; five frozen seeds; official validation calibration and official test evaluation.",
        f"- Risk: paired bounded-loss excess versus Always-SCAGE, epsilon in {args.epsilons}, delta={args.delta}.",
        "- Random, uncertainty, AFA-greedy, and GeoAcquire use the same candidate budgets, experts, splits, and EB fixed-sequence test.",
        "- Random scores are deterministic hashes fixed before calibration.",
        "- Uncertainty is predictive entropy for classification and the frozen five-seed F0 ensemble standard deviation for regression.",
        "- AFA-greedy is a one-step cost-aware acquisition heuristic: F0 uncertainty divided by a cheap heavy-atom/rotatable-bond cost proxy.",
        "- GeoAcquire-Full uses the OOF learned geometry-value score. Vanilla-LTT replaces EB with Hoeffding; w/o EB/LTT keeps the router and uses naive empirical calibration.",
        "- Candidate order is prespecified by target budget before calibration. Test labels never select a policy.",
        "- Values are macro averages over tasks per seed, then mean +/- sample std over five seeds.",
        "",
        "## Main Results",
        "",
        display.to_markdown(index=False),
        "",
        "## Provenance",
        "",
        "- All rows in this table were rerun by this script from frozen OOF/expert-prediction caches; none are copied from an external paper.",
        "- The final implementation is binary F0-versus-SCAGE routing. No multi-stage hierarchical acquisition claim is supported by this experiment.",
    ]
    path = Path("reports") / f"{args.run_name}_analysis.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    args.seeds = [int(x) for x in (args.seeds or cfg.get("seeds") or DEFAULT_SEEDS)]
    args.budgets = [float(x) for x in (args.budgets or DEFAULT_BUDGETS)]
    args.epsilons = [float(x) for x in (args.epsilons or DEFAULT_EPSILONS)]
    task_filter = set(args.tasks or [])
    tasks = []
    for spec in cfg.get("tasks", []):
        label = task_label(spec)
        if task_filter and label not in task_filter and str(spec.get("name")) not in task_filter:
            continue
        tasks.append((label, str(spec.get("type", "regression"))))
    if not tasks:
        raise RuntimeError("No tasks selected")
    ensure_dirs("reports", "reports/tables", Path("artifacts") / args.run_name)
    args_dict = vars(args).copy()
    jobs = [(label, task_type, seed, args_dict) for label, task_type in tasks for seed in args.seeds]
    raw_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    max_workers = min(int(args.max_workers), len(jobs), max(1, (os.cpu_count() or 64) - 30))
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(run_one, *job): job[:3] for job in jobs}
        for completed, future in enumerate(as_completed(futures), start=1):
            label, task_type, seed = futures[future]
            rows, details = future.result()
            raw_rows.extend(rows)
            detail_rows.extend(details)
            print(json.dumps({"completed": completed, "total": len(jobs), "task": label, "seed": seed}), flush=True)

    raw = pd.DataFrame(raw_rows).sort_values(["epsilon", "method", "task", "seed"]).reset_index(drop=True)
    details = pd.DataFrame(detail_rows).sort_values(["epsilon", "method", "task", "seed", "candidate_index"]).reset_index(drop=True)
    seed_summary = summarize_by_seed(raw)
    main_summary = summarize_main(seed_summary)
    task_summary = summarize_tasks(raw)
    base = Path("reports/tables") / f"table_{args.run_name}"
    write_table(raw, base.with_suffix(".csv"))
    write_table(details, base.with_name(base.name + "_candidate_tests.csv"))
    write_table(seed_summary, base.with_name(base.name + "_by_seed.csv"))
    write_table(main_summary, base.with_name(base.name + "_main.csv"))
    write_table(task_summary, base.with_name(base.name + "_by_task.csv"))
    report = write_report(args, main_summary)
    write_json(
        Path("artifacts") / args.run_name / "summary.json",
        {
            "run_name": args.run_name,
            "tasks": [label for label, _ in tasks],
            "seeds": args.seeds,
            "epsilons": args.epsilons,
            "delta": args.delta,
            "budgets": args.budgets,
            "rows": len(raw),
            "candidate_test_rows": len(details),
            "report": str(report),
            "expert_predictions": "frozen_step19_self_rerun",
        },
    )
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
