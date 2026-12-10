#!/usr/bin/env python3
"""Calibration-size power audit for EB versus betting on one frozen router."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.acquisition_baselines import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_EPSILONS,
    DEFAULT_SEEDS,
    VALUE_FEATURES,
    aligned_split,
    cv_value_predictions,
    descriptor_features,
    evaluate,
    fit_value_model,
    make_candidates,
    read_oof,
    regression_scale,
    write_table,
)
from experiments.betting_benchmark import certify  # noqa: E402
from geoacquire.tdc_io import task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/tdc22.yaml")
    p.add_argument("--run-name", default="calibration_sweep")
    p.add_argument("--policy-run-name", default="tdc22_predictions")
    p.add_argument("--value-run-name", default="tdc22_oof")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--budgets", nargs="*", type=float, default=None)
    p.add_argument("--epsilons", nargs="*", type=float, default=None)
    p.add_argument("--calibration-n", nargs="*", type=int, default=None)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--max-workers", type=int, default=48)
    p.add_argument("--lgbm-n-jobs", type=int, default=2)
    p.add_argument("--value-trees", type=int, default=400)
    p.add_argument("--value-learning-rate", type=float, default=0.03)
    p.add_argument("--value-num-leaves", type=int, default=31)
    p.add_argument("--value-min-child-samples", type=int, default=10)
    p.add_argument("--cv-folds", type=int, default=5)
    return p.parse_args()


def subset_candidates(candidates: list[dict[str, Any]], idx: np.ndarray) -> list[dict[str, Any]]:
    out = []
    for candidate in candidates:
        row = dict(candidate)
        for key in ("route", "pred", "loss", "reference_loss", "f0_loss"):
            row[key] = np.asarray(candidate[key])[idx]
        row["cost"] = float(np.mean(row["route"]))
        out.append(row)
    return out


def nested_permutation(label: str, seed: int, n: int) -> np.ndarray:
    digest = hashlib.sha256(f"GeoAcquire|cal-power|{label}|{seed}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return rng.permutation(n)


def run_one(label: str, task_type: str, seed: int, args_dict: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    args = argparse.Namespace(**args_dict)
    oof = read_oof(args.value_run_name, label, seed)
    scale = 1.0 if task_type == "classification" else regression_scale(oof)
    feature_cols = [f"valuefeat_{name}" for name in VALUE_FEATURES]
    x_oof = (
        oof[feature_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    delta = pd.to_numeric(oof["delta_loss"], errors="coerce").to_numpy(dtype=float)
    oof_score = cv_value_predictions(oof, args, seed)
    value_model = fit_value_model(x_oof, delta, seed + 707, args)

    frames: dict[str, pd.DataFrame] = {}
    f0s: dict[str, np.ndarray] = {}
    experts: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    for split_name in ("valid", "test"):
        frame, f0, expert = aligned_split(args.policy_run_name, label, seed, split_name)
        features = descriptor_features(frame["smiles"].tolist(), f0, task_type)
        frames[split_name] = frame
        f0s[split_name] = f0
        experts[split_name] = expert
        scores[split_name] = np.asarray(value_model.predict(features[VALUE_FEATURES].to_numpy(dtype=np.float32)), dtype=float)

    cal_candidates = make_candidates("geo_value", oof_score, scores["valid"], frames["valid"], f0s["valid"], experts["valid"], task_type, scale, args.budgets)
    test_candidates = make_candidates("geo_value", oof_score, scores["test"], frames["test"], f0s["test"], experts["test"], task_type, scale, args.budgets)
    diagnostics = {
        "oof_value_spearman": float(pd.Series(delta).corr(pd.Series(oof_score), method="spearman")),
        "oof_n": int(len(oof)),
        "oof_delta_mean": float(np.mean(delta)),
    }
    permutation = nested_permutation(label, seed, len(frames["valid"]))
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for target_n in args.calibration_n:
        effective_n = min(int(target_n), len(permutation))
        idx = permutation[:effective_n]
        subset = subset_candidates(cal_candidates, idx)
        for calibrator in ("eb_fixed_sequence", "betting_fixed_sequence"):
            method = "GeoAcquire_EB_LTT" if calibrator.startswith("eb_") else "GeoAcquire_Betting_LTT"
            for epsilon in args.epsilons:
                selected, detail = certify(subset, epsilon, args.delta, calibrator)
                detail.insert(0, "task", label)
                detail.insert(1, "task_type", task_type)
                detail.insert(2, "seed", seed)
                detail.insert(3, "target_calibration_n", target_n)
                detail.insert(4, "effective_calibration_n", effective_n)
                detail.insert(5, "method", method)
                details.extend(detail.to_dict("records"))
                row = evaluate(label, task_type, seed, epsilon, args.delta, method, "geo_value", calibrator, selected, cal_candidates, test_candidates, frames["test"], detail, diagnostics)
                row["target_calibration_n"] = target_n
                row["effective_calibration_n"] = effective_n
                rows.append(row)
    return rows, details


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(["target_calibration_n", "method", "epsilon"], as_index=False)
        .agg(
            task_seed_rows=("task", "size"),
            mean_effective_n=("effective_calibration_n", "mean"),
            cost_saving_mean=("cost_saving", "mean"),
            cost_saving_std=("cost_saving", "std"),
            test_excess_loss_mean=("test_excess_loss", "mean"),
            violation_rate=("violation", "mean"),
            certified_candidates_mean=("certified_candidate_count", "mean"),
        )
        .sort_values(["epsilon", "method", "target_calibration_n"])
        .reset_index(drop=True)
    )


def write_report(args: argparse.Namespace, summary: pd.DataFrame) -> Path:
    lines = [
        "# cached Calibration-Power Curve",
        "",
        "The OOF value router, candidate grid, official test, and risk target are fixed. Only the size of a deterministic nested official-valid calibration subset and the certifier (EB versus betting) change.",
        "",
        summary.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        "Rows reuse the same official valid/test observations across sizes and seeds. This is a sample-efficiency sensitivity analysis, not a collection of independent calibration trials and not an external confirmation benchmark.",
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
    args.calibration_n = [int(x) for x in (args.calibration_n or [50, 100, 200, 500, 1000, 1000000000])]
    tasks = [(task_label(t), str(t.get("type", "regression"))) for t in cfg.get("tasks", []) if not args.tasks or task_label(t) in set(args.tasks)]
    ensure_dirs()
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    args_dict = vars(args).copy()
    with ProcessPoolExecutor(max_workers=min(args.max_workers, len(tasks) * len(args.seeds))) as pool:
        futures = {pool.submit(run_one, label, task_type, seed, args_dict): (label, seed) for label, task_type in tasks for seed in args.seeds}
        for future in as_completed(futures):
            label, seed = futures[future]
            try:
                one_rows, one_details = future.result()
                rows.extend(one_rows)
                details.extend(one_details)
            except Exception as exc:
                errors.append({"task": label, "seed": seed, "error": repr(exc)})
    if errors:
        raise RuntimeError(json.dumps(errors, indent=2))
    raw = pd.DataFrame(rows).sort_values(["epsilon", "method", "target_calibration_n", "task", "seed"]).reset_index(drop=True)
    detail = pd.DataFrame(details).sort_values(["epsilon", "method", "target_calibration_n", "task", "seed", "candidate_index"]).reset_index(drop=True)
    table = summarize(raw)
    prefix = Path("reports/tables") / f"table_{args.run_name}"
    write_table(raw, Path(str(prefix) + ".csv"))
    write_table(detail, Path(str(prefix) + "_candidate_tests.csv"))
    write_table(table, Path(str(prefix) + "_summary.csv"))
    report = write_report(args, table)
    write_json(Path("artifacts") / args.run_name / "summary.json", {"status": "ok", "rows": len(raw), "report": str(report)})
    print(table.to_string(index=False))
    print(report)


if __name__ == "__main__":
    main()
