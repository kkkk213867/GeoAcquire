#!/usr/bin/env python3
"""Benchmark a bounded-loss betting LTT calibrator for acquisition policies.

For a fixed candidate let Z be its paired excess loss in [-1, 1].  To test
H0: E[Z] >= epsilon, each negative bet lambda defines

    prod_i (1 + lambda * (Z_i - epsilon)).

The process is a nonnegative supermartingale under H0.  A fixed prior mixture
over bets is therefore an e-value.  Candidate order and mixture weights are
fixed before calibration; fixed-sequence testing retains family-wise validity.
"""

from __future__ import annotations

import argparse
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

from experiments.acquisition_baselines import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_EPSILONS,
    DEFAULT_SEEDS,
    aligned_split,
    empirical_bernstein_ucb,
    evaluate,
    make_candidates,
    prepare_scores,
    read_oof,
    regression_scale,
    summarize_by_seed,
    summarize_main,
    summarize_tasks,
    write_table,
)
from geoacquire.tdc_io import task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, write_json  # noqa: E402


ETA_GRID = np.asarray([0.03, 0.06, 0.10, 0.18, 0.30, 0.45, 0.62, 0.78, 0.90, 0.97])
METHODS = {
    "Random_EB_LTT": ("random", "eb_fixed_sequence"),
    "Random_Betting_LTT": ("random", "betting_fixed_sequence"),
    "Uncertainty_EB_LTT": ("uncertainty", "eb_fixed_sequence"),
    "Uncertainty_Betting_LTT": ("uncertainty", "betting_fixed_sequence"),
    "AFA_Greedy_EB_LTT": ("afa_greedy", "eb_fixed_sequence"),
    "AFA_Greedy_Betting_LTT": ("afa_greedy", "betting_fixed_sequence"),
    "GeoAcquire_EB_LTT": ("geo_value", "eb_fixed_sequence"),
    "GeoAcquire_Betting_LTT": ("geo_value", "betting_fixed_sequence"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tdc22.yaml")
    parser.add_argument("--run-name", default="betting_benchmark")
    parser.add_argument("--policy-run-name", default="tdc22_predictions")
    parser.add_argument("--value-run-name", default="tdc22_oof")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--budgets", nargs="*", type=float, default=None)
    parser.add_argument("--epsilons", nargs="*", type=float, default=None)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--max-workers", type=int, default=24)
    parser.add_argument("--lgbm-n-jobs", type=int, default=3)
    parser.add_argument("--value-trees", type=int, default=400)
    parser.add_argument("--value-learning-rate", type=float, default=0.03)
    parser.add_argument("--value-num-leaves", type=int, default=31)
    parser.add_argument("--value-min-child-samples", type=int, default=10)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def logmeanexp(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    maximum = float(np.max(finite))
    if np.isneginf(maximum):
        return -float("inf")
    return maximum + math.log(float(np.mean(np.exp(finite - maximum))))


def betting_log_evalue(values: np.ndarray, epsilon: float) -> float:
    """One-sided mixture e-value for H0: E[Z] >= epsilon."""
    z = np.clip(np.asarray(values, dtype=float), -1.0, 1.0)
    eps = float(epsilon)
    if not -1.0 < eps < 1.0:
        raise ValueError(f"epsilon must be in (-1, 1), got {eps}")
    lambdas = -ETA_GRID / (1.0 - eps)
    log_capitals = []
    for lam in lambdas:
        factors = 1.0 + lam * (z - eps)
        if np.any(factors <= 0.0):
            log_capitals.append(-float("inf"))
        else:
            log_capitals.append(float(np.log(factors).sum()))
    return float(logmeanexp(np.asarray(log_capitals)))


def certify(
    candidates: list[dict[str, Any]],
    epsilon: float,
    delta: float,
    calibrator: str,
) -> tuple[int, pd.DataFrame]:
    rows = []
    passed = []
    log_threshold = math.log(1.0 / float(delta))
    for index, candidate in enumerate(candidates):
        diff = np.asarray(candidate["loss"]) - np.asarray(candidate["reference_loss"])
        mean = float(np.mean(diff))
        variance = float(np.var(diff, ddof=1)) if len(diff) > 1 else 0.0
        if candidate["policy"] == "Always_SCAGE":
            eb_ucb = 0.0
            log_evalue = float("inf")
            is_pass = True
        else:
            _, _, eb_ucb = empirical_bernstein_ucb(diff, delta, width=2.0)
            log_evalue = betting_log_evalue(diff, epsilon)
            if calibrator == "eb_fixed_sequence":
                is_pass = eb_ucb <= epsilon
            elif calibrator == "betting_fixed_sequence":
                is_pass = log_evalue >= log_threshold
            else:
                raise ValueError(calibrator)
        passed.append(bool(is_pass))
        rows.append(
            {
                "candidate_index": index,
                "policy": candidate["policy"],
                "budget_target": candidate["budget_target"],
                "cost_fraction_cal": candidate["cost"],
                "cal_excess_loss_mean": mean,
                "cal_excess_loss_var": variance,
                "eb_ucb": eb_ucb,
                "hoeffding_ucb": np.nan,
                "betting_log_evalue": log_evalue,
                "betting_log_threshold": log_threshold,
            }
        )

    certified = np.zeros(len(candidates), dtype=bool)
    order = sorted(range(len(candidates)), key=lambda i: candidates[i]["budget_target"], reverse=True)
    for index in order:
        if passed[index]:
            certified[index] = True
        else:
            break
    eligible = np.flatnonzero(certified)
    selected = (
        int(np.argmax([candidate["budget_target"] for candidate in candidates]))
        if len(eligible) == 0
        else int(min(eligible, key=lambda i: candidates[int(i)]["budget_target"]))
    )
    detail = pd.DataFrame(rows)
    detail["calibrator"] = calibrator
    detail["epsilon"] = epsilon
    detail["delta"] = delta
    detail["certified"] = certified
    detail["selected"] = detail["candidate_index"].eq(selected)
    return selected, detail


def run_one(
    label: str,
    task_type: str,
    seed: int,
    args_dict: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    args = argparse.Namespace(**args_dict)
    seeds = [int(x) for x in args.seeds]
    budgets = [float(x) for x in args.budgets]
    oof = read_oof(args.value_run_name, label, seed)
    scale = 1.0 if task_type == "classification" else regression_scale(oof)
    split_frames: dict[str, pd.DataFrame] = {}
    split_f0: dict[str, np.ndarray] = {}
    split_scage: dict[str, np.ndarray] = {}
    for split in ["valid", "test"]:
        frame, f0, scage = aligned_split(args.policy_run_name, label, seed, split)
        split_frames[split], split_f0[split], split_scage[split] = frame, f0, scage
    oof_scores, split_scores, diagnostics = prepare_scores(
        label, task_type, seed, seeds, oof, split_frames, split_f0, args
    )
    cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for family in sorted(set(family for family, _ in METHODS.values())):
        for split in ["valid", "test"]:
            cache[(family, split)] = make_candidates(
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
        for epsilon in args.epsilons:
            selected, detail = certify(cache[(family, "valid")], float(epsilon), float(args.delta), calibrator)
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
                    cache[(family, "valid")],
                    cache[(family, "test")],
                    split_frames["test"],
                    detail,
                    diagnostics,
                )
            )
    return rows, detail_rows


def write_report(args: argparse.Namespace, main: pd.DataFrame, task_summary: pd.DataFrame) -> Path:
    cols = [
        "method", "epsilon", "seeds", "tasks", "cost_saving_mean", "cost_saving_std",
        "test_excess_loss_mean", "violation_mean", "primary_metric_regret_mean",
    ]
    active = (
        task_summary.assign(active=task_summary["cost_saving_mean"] > 0.01)
        .groupby(["method", "epsilon"], as_index=False)["active"]
        .sum()
        .rename(columns={"active": "tasks_with_gt_1pct_saving"})
    )
    display = main[cols].merge(active, on=["method", "epsilon"], how="left")
    lines = [
        "# cached Betting-LTT Calibration Benchmark",
        "",
        "## Protocol",
        "",
        "- TDC22, frozen five seeds, frozen F0/SCAGE predictions, and the cached candidate policies.",
        "- The betting e-value tests the bounded paired excess directly using a fixed mixture of negative bets.",
        "- Bet grid, mixture weights, candidate budgets, and fixed-sequence order are fixed before calibration labels.",
        "- The same betting calibrator is applied to Random, Uncertainty, AFA-Greedy, and GeoAcquire.",
        "- Official validation calibrates; official test evaluates once. Values aggregate tasks within seed, then five seeds.",
        "",
        "## Main results",
        "",
        display.to_markdown(index=False),
        "",
        "## Claim boundary",
        "",
        "- Betting-based bounded-mean testing is prior statistical machinery, not by itself a GeoAcquire novelty claim.",
        "- Any routing claim must compare GeoAcquire against competitors under the same calibrator.",
        "- Historical test inspection means these results are developmental evidence; a new untouched confirmation set remains required.",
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
    jobs = [(label, task_type, seed, vars(args).copy()) for label, task_type in tasks for seed in args.seeds]
    raw_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    workers = min(int(args.max_workers), len(jobs), max(1, (os.cpu_count() or 64) - 30))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, *job): job[:3] for job in jobs}
        for completed, future in enumerate(as_completed(futures), start=1):
            rows, details = future.result()
            raw_rows.extend(rows)
            detail_rows.extend(details)
            label, _, seed = futures[future]
            print(json.dumps({"completed": completed, "total": len(jobs), "task": label, "seed": seed}), flush=True)

    raw = pd.DataFrame(raw_rows).sort_values(["epsilon", "method", "task", "seed"]).reset_index(drop=True)
    details = pd.DataFrame(detail_rows).sort_values(
        ["epsilon", "method", "task", "seed", "candidate_index"]
    ).reset_index(drop=True)
    seed_summary = summarize_by_seed(raw)
    main_summary = summarize_main(seed_summary)
    task_summary = summarize_tasks(raw)
    base = Path("reports/tables") / f"table_{args.run_name}"
    write_table(raw, base.with_suffix(".csv"))
    write_table(details, base.with_name(base.name + "_candidate_tests.csv"))
    write_table(seed_summary, base.with_name(base.name + "_by_seed.csv"))
    write_table(main_summary, base.with_name(base.name + "_main.csv"))
    write_table(task_summary, base.with_name(base.name + "_by_task.csv"))
    report = write_report(args, main_summary, task_summary)
    write_json(
        Path("artifacts") / args.run_name / "summary.json",
        {
            "run_name": args.run_name,
            "tasks": [label for label, _ in tasks],
            "seeds": args.seeds,
            "epsilons": args.epsilons,
            "delta": args.delta,
            "budgets": args.budgets,
            "eta_grid": ETA_GRID.tolist(),
            "rows": len(raw),
            "candidate_test_rows": len(details),
            "report": str(report),
        },
    )
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
