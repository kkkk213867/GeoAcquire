#!/usr/bin/env python3
"""Diagnose routing, certification, and expert-pair bottlenecks.

The label-aware oracle policies in this script are diagnostic upper bounds.
They use split labels to rank examples and therefore are neither deployable nor
covered by the formal LTT guarantee.  Formal GeoAcquire and Random results are
loaded unchanged from cached.
"""

from __future__ import annotations

import argparse
import json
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

from geoacquire.routing import CLASSIFICATION, bounded_losses  # noqa: E402
from experiments.acquisition_baselines import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_EPSILONS,
    DEFAULT_SEEDS,
    aligned_split,
    certify,
    evaluate,
    read_oof,
    regression_scale,
    summarize_by_seed,
    summarize_main,
    summarize_tasks,
    write_table,
)
from geoacquire.tdc_io import task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, write_json  # noqa: E402


FORMAL_METHODS = [
    "Random_Acquisition_EB_LTT",
    "GeoAcquire_wo_EB_LTT",
    "GeoAcquire_Full",
]
ORACLE_EB = "LabelAware_Oracle_EB_LTT_Diagnostic"
ORACLE_NOCERT = "LabelAware_Oracle_NoCert_UpperBound"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tdc22.yaml")
    parser.add_argument("--run-name", default="oracle_analysis")
    parser.add_argument("--policy-run-name", default="tdc22_predictions")
    parser.add_argument("--value-run-name", default="tdc22_oof")
    parser.add_argument(
        "--run_-table",
        default="reports/tables/table_acquisition_baselines.csv",
    )
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--budgets", nargs="*", type=float, default=None)
    parser.add_argument("--epsilons", nargs="*", type=float, default=None)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--max-workers", type=int, default=24)
    return parser.parse_args()


def top_fraction_route(score: np.ndarray, budget: float) -> np.ndarray:
    """Acquire the exact top-k score examples with deterministic tie handling."""
    n = len(score)
    k = int(np.rint(float(budget) * n))
    k = min(max(k, 0), n)
    route = np.zeros(n, dtype=bool)
    if k:
        clean = np.nan_to_num(np.asarray(score, dtype=float), nan=-np.inf)
        order = np.lexsort((np.arange(n), -clean))
        route[order[:k]] = True
    return route


def make_oracle_candidates(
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
    true_benefit = f0_loss - scage_loss
    candidates: list[dict[str, Any]] = []

    for budget in [0.0, *sorted(set(x for x in budgets if 0.0 < x < 1.0)), 1.0]:
        route = top_fraction_route(true_benefit, budget)
        pred = np.where(route, scage_pred, f0_pred)
        policy = "Always_F0" if budget == 0.0 else "Always_SCAGE" if budget == 1.0 else f"Budget_{budget:.2f}"
        candidates.append(
            {
                "policy": policy,
                "family": "label_aware_oracle",
                "budget_target": float(budget),
                "threshold_from_oof": np.nan,
                "route": route,
                "pred": np.asarray(pred, dtype=float),
                "loss": bounded_losses(task_type, y, pred, scale),
                "reference_loss": scage_loss,
                "f0_loss": f0_loss,
                "cost": float(np.mean(route)),
            }
        )
    return candidates


def run_one(
    label: str,
    task_type: str,
    seed: int,
    args_dict: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    args = argparse.Namespace(**args_dict)
    oof = read_oof(args.value_run_name, label, seed)
    scale = 1.0 if task_type == CLASSIFICATION else regression_scale(oof)
    split_frames: dict[str, pd.DataFrame] = {}
    candidates: dict[str, list[dict[str, Any]]] = {}
    for split in ["valid", "test"]:
        frame, f0, scage = aligned_split(args.policy_run_name, label, seed, split)
        split_frames[split] = frame
        candidates[split] = make_oracle_candidates(
            frame, f0, scage, task_type, scale, [float(x) for x in args.budgets]
        )

    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    diagnostics = {
        "oof_value_spearman": np.nan,
        "oof_n": int(len(oof)),
        "oof_delta_mean": float(pd.to_numeric(oof["delta_loss"], errors="coerce").mean()),
    }
    for epsilon in args.epsilons:
        epsilon = float(epsilon)
        selected, detail = certify(candidates["valid"], epsilon, float(args.delta), "eb_fixed_sequence")
        detail.insert(0, "task", label)
        detail.insert(1, "task_type", task_type)
        detail.insert(2, "seed", seed)
        detail.insert(3, "method", ORACLE_EB)
        detail.insert(4, "acquisition_family", "label_aware_oracle")
        detail["oracle_label_use"] = True
        detail["formal_guarantee_valid"] = False
        details.extend(detail.to_dict("records"))
        row = evaluate(
            label,
            task_type,
            seed,
            epsilon,
            float(args.delta),
            ORACLE_EB,
            "label_aware_oracle",
            "eb_fixed_sequence_diagnostic",
            selected,
            candidates["valid"],
            candidates["test"],
            split_frames["test"],
            detail,
            diagnostics,
        )
        row.update(oracle_label_use=True, formal_guarantee_valid=False)
        rows.append(row)

        # Absolute empirical frontier: ranking and selection both use test labels.
        selected, detail = certify(candidates["test"], epsilon, float(args.delta), "naive_empirical")
        detail.insert(0, "task", label)
        detail.insert(1, "task_type", task_type)
        detail.insert(2, "seed", seed)
        detail.insert(3, "method", ORACLE_NOCERT)
        detail.insert(4, "acquisition_family", "label_aware_oracle")
        detail["oracle_label_use"] = True
        detail["formal_guarantee_valid"] = False
        details.extend(detail.to_dict("records"))
        row = evaluate(
            label,
            task_type,
            seed,
            epsilon,
            float(args.delta),
            ORACLE_NOCERT,
            "label_aware_oracle",
            "test_empirical_upper_bound",
            selected,
            candidates["test"],
            candidates["test"],
            split_frames["test"],
            detail,
            diagnostics,
        )
        row.update(oracle_label_use=True, formal_guarantee_valid=False)
        rows.append(row)
    return rows, details


def bottleneck_table(raw: pd.DataFrame) -> pd.DataFrame:
    means = (
        raw.groupby(["task", "task_type", "epsilon", "method"], as_index=False)["cost_saving"]
        .mean()
        .pivot(index=["task", "task_type", "epsilon"], columns="method", values="cost_saving")
        .reset_index()
    )
    for method in [*FORMAL_METHODS, ORACLE_EB, ORACLE_NOCERT]:
        if method not in means:
            means[method] = np.nan
    means["certification_gap"] = means[ORACLE_NOCERT] - means[ORACLE_EB]
    means["routing_gap"] = means[ORACLE_EB] - means["GeoAcquire_Full"]
    means["total_gap_to_oracle"] = means[ORACLE_NOCERT] - means["GeoAcquire_Full"]

    def classify(row: pd.Series) -> str:
        tol = 0.01
        if row[ORACLE_NOCERT] <= tol:
            return "expert_pair_or_risk_infeasible"
        if row[ORACLE_EB] <= tol:
            return "certification_power"
        if row["GeoAcquire_Full"] <= tol and row["routing_gap"] > tol:
            return "router_ranking"
        if row["certification_gap"] > tol and row["routing_gap"] > tol:
            return "mixed_router_and_certification"
        if row["certification_gap"] > tol:
            return "certification_power"
        if row["routing_gap"] > tol:
            return "router_ranking"
        return "near_oracle_or_grid_limited"

    means["primary_bottleneck"] = means.apply(classify, axis=1)
    return means.sort_values(["epsilon", "primary_bottleneck", "task"]).reset_index(drop=True)


def write_report(args: argparse.Namespace, main: pd.DataFrame, bottlenecks: pd.DataFrame) -> Path:
    cols = [
        "method", "epsilon", "seeds", "tasks", "cost_saving_mean", "cost_saving_std",
        "test_excess_loss_mean", "violation_mean", "primary_metric_regret_mean",
    ]
    display = main[cols].copy()
    counts = (
        bottlenecks.groupby(["epsilon", "primary_bottleneck"])["task"]
        .nunique()
        .rename("tasks")
        .reset_index()
    )
    lines = [
        "# cached Oracle and Bottleneck Analysis",
        "",
        "## Scope and validity",
        "",
        "- GeoAcquire and Random rows are copied unchanged from the frozen cached rerun.",
        "- LabelAware Oracle ranks examples using the true split-specific paired loss difference.",
        "- Both Oracle variants are non-deployable diagnostics and have no formal LTT guarantee.",
        "- Oracle+EB uses the same EB formula, delta, fixed budget order, and validation/test sizes only to diagnose finite-sample certification power.",
        "- No Oracle number may be presented as a usable method or a guaranteed policy.",
        "",
        "## Macro results",
        "",
        display.to_markdown(index=False),
        "",
        "## Task-level bottleneck counts",
        "",
        counts.to_markdown(index=False),
        "",
        "## Interpretation rule",
        "",
        "- Oracle-NoCert near zero: the frozen expert pair/risk definition leaves no useful room.",
        "- Oracle-NoCert positive but Oracle+EB near zero: finite calibration power is the main blocker.",
        "- Oracle+EB positive but GeoAcquire near zero: router ranking is the main blocker.",
        "- Positive certification and routing gaps: both layers require work.",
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

    run_ = pd.read_csv(args.run_table)
    run_ = run_[
        run_["method"].isin(FORMAL_METHODS)
        & run_["task"].isin([x[0] for x in tasks])
        & run_["seed"].isin(args.seeds)
        & run_["epsilon"].isin(args.epsilons)
    ].copy()
    expected = len(tasks) * len(args.seeds) * len(args.epsilons) * len(FORMAL_METHODS)
    if len(run_) != expected:
        raise RuntimeError(f"Incomplete cached subset: rows={len(run_)}, expected={expected}")
    run_["oracle_label_use"] = False
    run_["formal_guarantee_valid"] = run_["method"].ne("GeoAcquire_wo_EB_LTT")

    ensure_dirs("reports", "reports/tables", Path("artifacts") / args.run_name)
    jobs = [(label, task_type, seed, vars(args).copy()) for label, task_type in tasks for seed in args.seeds]
    oracle_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    workers = min(int(args.max_workers), len(jobs), max(1, (os.cpu_count() or 64) - 30))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, *job): job[:3] for job in jobs}
        for completed, future in enumerate(as_completed(futures), start=1):
            rows, details = future.result()
            oracle_rows.extend(rows)
            detail_rows.extend(details)
            label, _, seed = futures[future]
            print(json.dumps({"completed": completed, "total": len(jobs), "task": label, "seed": seed}), flush=True)

    raw = pd.concat([run_, pd.DataFrame(oracle_rows)], ignore_index=True, sort=False)
    raw = raw.sort_values(["epsilon", "method", "task", "seed"]).reset_index(drop=True)
    details = pd.DataFrame(detail_rows).sort_values(
        ["epsilon", "method", "task", "seed", "candidate_index"]
    ).reset_index(drop=True)
    seed_summary = summarize_by_seed(raw)
    main_summary = summarize_main(seed_summary)
    task_summary = summarize_tasks(raw)
    bottlenecks = bottleneck_table(raw)
    base = Path("reports/tables") / f"table_{args.run_name}"
    write_table(raw, base.with_suffix(".csv"))
    write_table(details, base.with_name(base.name + "_oracle_candidate_tests.csv"))
    write_table(seed_summary, base.with_name(base.name + "_by_seed.csv"))
    write_table(main_summary, base.with_name(base.name + "_main.csv"))
    write_table(task_summary, base.with_name(base.name + "_by_task.csv"))
    write_table(bottlenecks, base.with_name(base.name + "_bottlenecks.csv"))
    report = write_report(args, main_summary, bottlenecks)
    write_json(
        Path("artifacts") / args.run_name / "summary.json",
        {
            "run_name": args.run_name,
            "tasks": [x[0] for x in tasks],
            "seeds": args.seeds,
            "epsilons": args.epsilons,
            "delta": args.delta,
            "rows": len(raw),
            "oracle_candidate_test_rows": len(details),
            "oracle_is_non_deployable": True,
            "oracle_formal_guarantee_valid": False,
            "report": str(report),
        },
    )
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
