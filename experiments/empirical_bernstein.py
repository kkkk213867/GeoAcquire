#!/usr/bin/env python3
"""Variance-adaptive LTT certification with empirical Bernstein bounds.

cached used Hoeffding bounds for all candidates. This script keeps the same
candidate policies, calibration split, and evaluation protocol, but replaces
the fixed-width Hoeffding test with an empirical-Bernstein upper confidence
bound on paired excess loss.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCAGE_ROOT = ROOT / "external" / "scage"
for path in [ROOT, SRC, SCAGE_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.risk_utilities import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_EPSILONS,
    DEFAULT_SEEDS,
    build_candidates,
    cal_eval_indices,
    choose_lowest_cost,
    evaluate_selection,
    holm_rejections,
    load_clean_splits,
    load_prediction,
    selected_tasks,
    subset_candidates,
    summarize,
)
from geoacquire.tdc_io import task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, set_seed, write_json  # noqa: E402


EB_METHODS = [
    "Naive_Empirical",
    "EB_Unadjusted",
    "EB_Bonferroni_LTT",
    "EB_Holm_LTT",
    "EB_FixedSequence_LTT",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tdc22_admet.yaml")
    parser.add_argument("--run-name", default="run_eb_ltt_risk_cost_tdc22")
    parser.add_argument("--policy-run-name", default="tdc22_predictions")
    parser.add_argument("--value-run-name", default="tdc22_oof")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--budgets", nargs="*", type=float, default=None)
    parser.add_argument("--epsilons", nargs="*", type=float, default=None)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--calibration-source", choices=["valid", "test_split"], default="valid")
    parser.add_argument("--calibration-frac", type=float, default=0.5)
    parser.add_argument("--split-mode", choices=["scaffold", "random"], default="scaffold")
    parser.add_argument("--ecfp-radius", type=int, default=2)
    parser.add_argument("--ecfp-bits", type=int, default=2048)
    parser.add_argument("--lgbm-n-jobs", type=int, default=64)
    parser.add_argument("--value-trees", type=int, default=400)
    parser.add_argument("--value-learning-rate", type=float, default=0.03)
    parser.add_argument("--value-num-leaves", type=int, default=31)
    parser.add_argument("--value-min-child-samples", type=int, default=10)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--smoke-n", type=int, default=None)
    parser.add_argument(
        "--eb-range-width",
        type=float,
        default=2.0,
        help="Range width for paired bounded-loss differences.",
    )
    return parser.parse_args()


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


def empirical_bernstein_pvalue(values: np.ndarray, epsilon: float, width: float = 2.0) -> float:
    """Invert the EB UCB to a conservative p-value-like threshold."""
    eps = float(epsilon)
    _, _, easy_ucb = empirical_bernstein_ucb(values, 1.0 - 1e-12, width=width)
    if easy_ucb > eps:
        return 1.0
    _, _, hard_ucb = empirical_bernstein_ucb(values, 1e-12, width=width)
    if hard_ucb <= eps:
        return 0.0
    lo, hi = 1e-12, 1.0 - 1e-12
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, _, ucb = empirical_bernstein_ucb(values, mid, width=width)
        if ucb <= eps:
            hi = mid
        else:
            lo = mid
    return float(hi)


def fixed_sequence_eb_rejections(ucbs_at_delta: np.ndarray, costs: np.ndarray, epsilon: float) -> np.ndarray:
    order = np.argsort(costs)[::-1]
    rejected = np.zeros(len(ucbs_at_delta), dtype=bool)
    for idx in order:
        if ucbs_at_delta[idx] <= float(epsilon):
            rejected[idx] = True
        else:
            break
    return rejected


def certify_candidates_eb(
    candidates: list[dict[str, Any]],
    cal_idx: np.ndarray,
    epsilon: float,
    delta: float,
    method: str,
    width: float,
) -> tuple[int, pd.DataFrame]:
    rows = []
    pvals = []
    costs = []
    ucbs_delta = []
    m = len(candidates)
    for i, cand in enumerate(candidates):
        diff = np.asarray(cand["loss"], dtype=float)[cal_idx] - np.asarray(cand["reference_loss"], dtype=float)[cal_idx]
        cost = float(cand["cost"])
        if cand["policy"] == "Always_SCAGE":
            mean_diff, var_diff, ucb_unadjusted = 0.0, 0.0, 0.0
            pvalue = 0.0
            ucb_bonferroni = 0.0
        else:
            mean_diff, var_diff, ucb_unadjusted = empirical_bernstein_ucb(diff, float(delta), width=width)
            _, _, ucb_bonferroni = empirical_bernstein_ucb(diff, float(delta) / float(m), width=width)
            pvalue = empirical_bernstein_pvalue(diff, float(epsilon), width=width)
        pvals.append(float(pvalue))
        costs.append(cost)
        ucbs_delta.append(float(ucb_unadjusted))
        rows.append(
            {
                "candidate_index": int(i),
                "policy": str(cand["policy"]),
                "budget_target": float(cand["budget_target"]),
                "cost_fraction_cal": cost,
                "cost_fraction_full": float(cand.get("full_cost", cost)),
                "cal_excess_loss_mean": float(mean_diff),
                "cal_excess_loss_var": float(var_diff),
                "pvalue": float(pvalue),
                "eb_ucb_delta_unadjusted": float(ucb_unadjusted),
                "eb_ucb_delta_bonferroni": float(ucb_bonferroni),
                "ucb_delta_unadjusted": float(ucb_unadjusted),
            }
        )

    pvals_arr = np.asarray(pvals, dtype=float)
    costs_arr = np.asarray(costs, dtype=float)
    ucbs_arr = np.asarray(ucbs_delta, dtype=float)
    if method == "Naive_Empirical":
        certified = np.asarray([row["cal_excess_loss_mean"] <= float(epsilon) for row in rows], dtype=bool)
    elif method == "EB_Unadjusted":
        certified = ucbs_arr <= float(epsilon)
    elif method == "EB_Bonferroni_LTT":
        certified = np.asarray([row["eb_ucb_delta_bonferroni"] <= float(epsilon) for row in rows], dtype=bool)
    elif method == "EB_Holm_LTT":
        certified = holm_rejections(pvals_arr, float(delta))
    elif method == "EB_FixedSequence_LTT":
        certified = fixed_sequence_eb_rejections(ucbs_arr, costs_arr, float(epsilon))
    else:
        raise ValueError(method)

    selected = choose_lowest_cost(certified, costs_arr)
    details = pd.DataFrame(rows)
    details["method"] = method
    details["epsilon"] = float(epsilon)
    details["certified"] = certified
    details["selected"] = False
    details.loc[details["candidate_index"].eq(selected), "selected"] = True
    return selected, details


def method_summary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in raw.groupby("method", dropna=False):
        rows.append(
            {
                "method": method,
                "rows": int(len(group)),
                "mean_selected_cost": float(group["selected_cost_fraction_full"].mean()),
                "mean_cost_saving_vs_scage": float(group["eval_cost_saving_vs_scage"].mean()),
                "mean_eval_excess_loss_vs_scage": float(group["eval_excess_loss_vs_scage"].mean()),
                "violation_rate": float(group["eval_violation"].mean()),
                "mean_certified_candidate_count": float(group["certified_candidate_count"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("method").reset_index(drop=True)


def method_epsilon_summary(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(["method", "epsilon"], dropna=False)
        .agg(
            rows=("task", "size"),
            tasks=("task", "nunique"),
            mean_cost_saving=("eval_cost_saving_vs_scage", "mean"),
            max_cost_saving=("eval_cost_saving_vs_scage", "max"),
            violation_rate=("eval_violation", "mean"),
            mean_excess_loss_vs_scage=("eval_excess_loss_vs_scage", "mean"),
            mean_loss_delta_vs_f0=("eval_loss_delta_vs_f0", "mean"),
            mean_primary_delta_vs_f0=("eval_policy_primary_delta_vs_f0", "mean"),
            mean_certified_candidate_count=("certified_candidate_count", "mean"),
            cheaper_seed_rows=("eval_cost_saving_vs_scage", lambda x: int((x > 1e-12).sum())),
        )
        .reset_index()
        .sort_values(["method", "epsilon"])
        .reset_index(drop=True)
    )


def task_epsilon_summary(raw: pd.DataFrame, epsilon: float, methods: list[str]) -> pd.DataFrame:
    sub = raw[np.isclose(raw["epsilon"], float(epsilon)) & raw["method"].isin(methods)].copy()
    rows = []
    for (method, task), group in sub.groupby(["method", "task"], sort=True):
        policy_set = ",".join(sorted(set(group["selected_policy"].astype(str))))
        rows.append(
            {
                "method": method,
                "task": task,
                "task_type": str(group["task_type"].iloc[0]),
                "epsilon": float(epsilon),
                "selected_policy_mode": group["selected_policy"].astype(str).value_counts().index[0],
                "selected_policy_set": policy_set,
                "geometry_policy_selected": any(
                    p.startswith("Budget_") and p != "Budget_0.00" for p in policy_set.split(",")
                ),
                "mean_selected_cost": float(group["selected_cost_fraction_full"].mean()),
                "mean_cost_saving": float(group["eval_cost_saving_vs_scage"].mean()),
                "violation_rate": float(group["eval_violation"].mean()),
                "mean_excess_loss_vs_scage": float(group["eval_excess_loss_vs_scage"].mean()),
                "mean_loss_delta_vs_f0": float(group["eval_loss_delta_vs_f0"].mean()),
                "mean_primary_delta_vs_f0": float(group["eval_policy_primary_delta_vs_f0"].mean()),
                "mean_policy_primary": float(group["eval_policy_primary"].mean()),
                "mean_f0_primary": float(group["eval_f0_primary"].mean()),
                "mean_scage_primary": float(group["eval_scage_primary"].mean()),
                "mean_certified_candidate_count": float(group["certified_candidate_count"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["method", "mean_cost_saving", "mean_loss_delta_vs_f0"], ascending=[True, False, False])


def write_table(df: pd.DataFrame, csv_path: Path, md_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    md_path.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")


def write_report(
    run_name: str,
    raw: pd.DataFrame,
    method_df: pd.DataFrame,
    method_eps: pd.DataFrame,
    task_eps005: pd.DataFrame,
    task_eps010: pd.DataFrame,
) -> dict[str, Any]:
    fs005 = method_eps[
        method_eps["method"].eq("EB_FixedSequence_LTT") & np.isclose(method_eps["epsilon"], 0.05)
    ].iloc[0]
    fs010 = method_eps[
        method_eps["method"].eq("EB_FixedSequence_LTT") & np.isclose(method_eps["epsilon"], 0.10)
    ].iloc[0]
    holm010 = method_eps[
        method_eps["method"].eq("EB_Holm_LTT") & np.isclose(method_eps["epsilon"], 0.10)
    ].iloc[0]
    naive010 = method_eps[
        method_eps["method"].eq("Naive_Empirical") & np.isclose(method_eps["epsilon"], 0.10)
    ].iloc[0]

    fs010_tasks = task_eps010[task_eps010["method"].eq("EB_FixedSequence_LTT")].copy()
    fs010_cheaper = fs010_tasks[fs010_tasks["mean_cost_saving"] > 1e-12]
    fs010_geometry = fs010_tasks[fs010_tasks["geometry_policy_selected"]]
    fs005_tasks = task_eps005[task_eps005["method"].eq("EB_FixedSequence_LTT")].copy()
    fs005_cheaper = fs005_tasks[fs005_tasks["mean_cost_saving"] > 1e-12]

    table_dir = Path("reports/tables")
    lines = [
        "# cached Empirical-Bernstein LTT Risk-Cost",
        "",
        "## Protocol",
        "",
        "- Same candidates, calibration source, evaluation split, budgets, and seeds as cached.",
        "- Difference from cached: certification uses a variance-adaptive empirical-Bernstein upper confidence bound on paired bounded-loss excess.",
        "- Reference risk remains excess bounded loss against Always-SCAGE; Always-SCAGE is the certified fallback.",
        "- This is a statistical-certification variant, not a new predictive model.",
        "",
        "## Method Summary",
        "",
        method_df.to_markdown(index=False),
        "",
        "## Method x Epsilon",
        "",
        method_eps.to_markdown(index=False),
        "",
        "## EB FixedSequence Cheaper Tasks at Epsilon 0.05",
        "",
        fs005_cheaper.to_markdown(index=False) if len(fs005_cheaper) else "none",
        "",
        "## EB FixedSequence Cheaper Tasks at Epsilon 0.10",
        "",
        fs010_cheaper.to_markdown(index=False) if len(fs010_cheaper) else "none",
        "",
        "## Interpretation",
        "",
        f"1. EB-FixedSequence at epsilon=0.05 saves {fs005['mean_cost_saving']:.4f} cost with violation rate {fs005['violation_rate']:.4f}; cheaper task count is {len(fs005_cheaper)}/22.",
        f"2. EB-FixedSequence at epsilon=0.10 saves {fs010['mean_cost_saving']:.4f} cost with violation rate {fs010['violation_rate']:.4f}; cheaper task count is {len(fs010_cheaper)}/22 and geometry-routed task count is {len(fs010_geometry)}/22.",
        f"3. EB-Holm at epsilon=0.10 saves {holm010['mean_cost_saving']:.4f}; Naive at the same epsilon saves {naive010['mean_cost_saving']:.4f} with violation rate {naive010['violation_rate']:.4f}.",
        "4. If EB closes much of the cached-to-cached gap without violations, it becomes the better certification layer; if not, the next audit should target calibration sample size.",
        "",
        "## References",
        "",
        "- Learn-then-Test / conformal risk control framing: https://arxiv.org/abs/2110.01052",
        "- Empirical Bernstein concentration for bounded variables: https://arxiv.org/abs/0907.3740",
        "",
        "## Tables",
        "",
        f"- Raw: `{table_dir / ('table_' + run_name + '.csv')}`",
        f"- Summary: `{table_dir / ('table_' + run_name + '_summary.csv')}`",
        f"- Candidate tests: `{table_dir / ('table_' + run_name + '_candidate_tests.csv')}`",
        f"- Method epsilon digest: `{table_dir / ('table_' + run_name + '_method_epsilon.csv')}`",
        f"- Task epsilon 0.05 digest: `{table_dir / ('table_' + run_name + '_task_epsilon005.csv')}`",
        f"- Task epsilon 0.10 digest: `{table_dir / ('table_' + run_name + '_task_epsilon010.csv')}`",
    ]
    report_path = Path("reports") / f"{run_name}_analysis.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "run_name": run_name,
        "eb_fixedsequence_eps005_cost_saving": float(fs005["mean_cost_saving"]),
        "eb_fixedsequence_eps005_violation_rate": float(fs005["violation_rate"]),
        "eb_fixedsequence_eps005_cheaper_tasks": int(len(fs005_cheaper)),
        "eb_fixedsequence_eps010_cost_saving": float(fs010["mean_cost_saving"]),
        "eb_fixedsequence_eps010_violation_rate": float(fs010["violation_rate"]),
        "eb_fixedsequence_eps010_cheaper_tasks": int(len(fs010_cheaper)),
        "eb_fixedsequence_eps010_geometry_tasks": int(len(fs010_geometry)),
        "eb_holm_eps010_cost_saving": float(holm010["mean_cost_saving"]),
        "naive_eps010_cost_saving": float(naive010["mean_cost_saving"]),
        "naive_eps010_violation_rate": float(naive010["violation_rate"]),
        "report": str(report_path),
    }


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    split_seed = int(cfg.get("seed", 2027))
    set_seed(split_seed)
    args.budgets = args.budgets or DEFAULT_BUDGETS
    epsilons = args.epsilons or DEFAULT_EPSILONS
    seeds = args.seeds or [int(s) for s in cfg.get("seeds", DEFAULT_SEEDS)]
    tasks = selected_tasks(cfg, set(args.tasks or [task_label(t) for t in cfg.get("tasks", [])]))
    ensure_dirs("reports/tables", Path("artifacts") / args.run_name)

    raw_rows: list[dict[str, Any]] = []
    detail_rows: list[pd.DataFrame] = []
    for task_spec in tasks:
        label = task_label(task_spec)
        task_type = str(task_spec.get("type", "regression"))
        splits = load_clean_splits(cfg, task_spec, args)
        for seed in seeds:
            if args.calibration_source == "valid":
                cal_df = splits["valid"]
                eval_df = splits["test"]
                cal_f0 = load_prediction(args.policy_run_name, "f0", label, int(seed), "valid", cal_df)
                cal_scage = load_prediction(args.policy_run_name, "scage", label, int(seed), "valid", cal_df)
                eval_f0 = load_prediction(args.policy_run_name, "f0", label, int(seed), "test", eval_df)
                eval_scage = load_prediction(args.policy_run_name, "scage", label, int(seed), "test", eval_df)
                cal_candidates = build_candidates(label, task_type, int(seed), cal_df, cal_f0, cal_scage, splits["train"], args)
                eval_candidates = build_candidates(label, task_type, int(seed), eval_df, eval_f0, eval_scage, splits["train"], args)
            else:
                full_df = splits["test"]
                f0_pred = load_prediction(args.policy_run_name, "f0", label, int(seed), "test", full_df)
                scage_pred = load_prediction(args.policy_run_name, "scage", label, int(seed), "test", full_df)
                full_candidates = build_candidates(label, task_type, int(seed), full_df, f0_pred, scage_pred, splits["train"], args)
                cal_idx, eval_idx = cal_eval_indices(full_df, args, split_seed + int(seed))
                cal_df = full_df.iloc[cal_idx].reset_index(drop=True)
                eval_df = full_df.iloc[eval_idx].reset_index(drop=True)
                cal_candidates = subset_candidates(full_candidates, cal_idx)
                eval_candidates = subset_candidates(full_candidates, eval_idx)
            cal_idx_all = np.arange(len(cal_df), dtype=int)
            for epsilon in epsilons:
                for method in EB_METHODS:
                    selected, detail = certify_candidates_eb(
                        cal_candidates,
                        cal_idx_all,
                        float(epsilon),
                        float(args.delta),
                        method,
                        float(args.eb_range_width),
                    )
                    detail.insert(0, "calibration_source", args.calibration_source)
                    detail.insert(1, "task", label)
                    detail.insert(2, "seed", int(seed))
                    detail.insert(3, "cal_n", int(len(cal_df)))
                    detail.insert(4, "eval_n", int(len(eval_df)))
                    detail_rows.append(detail)
                    raw_rows.append(
                        evaluate_selection(
                            label,
                            task_type,
                            int(seed),
                            float(epsilon),
                            float(args.delta),
                            method,
                            selected,
                            cal_candidates,
                            eval_candidates,
                            cal_df,
                            eval_df,
                            detail,
                            args.calibration_source,
                        )
                    )

    raw = (
        pd.DataFrame(raw_rows)
        .sort_values(["calibration_source", "task", "seed", "epsilon", "method"])
        .reset_index(drop=True)
    )
    detail_df = pd.concat(detail_rows, ignore_index=True) if detail_rows else pd.DataFrame()
    summary_df = summarize(raw)
    method_df = method_summary(raw)
    method_eps = method_epsilon_summary(raw)
    task_eps005 = task_epsilon_summary(raw, 0.05, ["EB_FixedSequence_LTT", "EB_Holm_LTT", "Naive_Empirical"])
    task_eps010 = task_epsilon_summary(raw, 0.10, ["EB_FixedSequence_LTT", "EB_Holm_LTT", "Naive_Empirical"])

    stem = f"table_{args.run_name}"
    tables = Path("reports/tables")
    write_table(raw, tables / f"{stem}.csv", tables / f"{stem}.md")
    write_table(summary_df, tables / f"{stem}_summary.csv", tables / f"{stem}_summary.md")
    write_table(method_df, tables / f"{stem}_method_summary.csv", tables / f"{stem}_method_summary.md")
    write_table(detail_df, tables / f"{stem}_candidate_tests.csv", tables / f"{stem}_candidate_tests.md")
    write_table(method_eps, tables / f"{stem}_method_epsilon.csv", tables / f"{stem}_method_epsilon.md")
    write_table(task_eps005, tables / f"{stem}_task_epsilon005.csv", tables / f"{stem}_task_epsilon005.md")
    write_table(task_eps010, tables / f"{stem}_task_epsilon010.csv", tables / f"{stem}_task_epsilon010.md")

    payload = write_report(args.run_name, raw, method_df, method_eps, task_eps005, task_eps010)
    payload.update(
        {
            "policy_run_name": args.policy_run_name,
            "value_run_name": args.value_run_name,
            "tasks": [task_label(t) for t in tasks],
            "seeds": [int(s) for s in seeds],
            "budgets": [float(x) for x in args.budgets],
            "epsilons": [float(x) for x in epsilons],
            "delta": float(args.delta),
            "calibration_source": args.calibration_source,
            "raw_rows": int(len(raw)),
            "candidate_test_rows": int(len(detail_df)),
            "summary_table": str(tables / f"{stem}_summary.csv"),
        }
    )
    write_json(Path("artifacts") / args.run_name / "summary.json", payload)
    print(method_df.to_markdown(index=False))


if __name__ == "__main__":
    main()
