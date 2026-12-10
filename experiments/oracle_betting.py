#!/usr/bin/env python3
"""Non-deployable label-aware oracle under the same betting-LTT certifier."""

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
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.acquisition_baselines import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_EPSILONS,
    DEFAULT_SEEDS,
    aligned_split,
    evaluate,
    read_oof,
    regression_scale,
    summarize_by_seed,
    summarize_main,
    summarize_tasks,
    write_table,
)
from experiments.oracle_analysis import make_oracle_candidates  # noqa: E402
from experiments.betting_benchmark import certify  # noqa: E402
from geoacquire.tdc_io import task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, write_json  # noqa: E402


METHOD = "LabelAware_Oracle_Betting_LTT_Diagnostic"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/tdc22.yaml")
    p.add_argument("--run-name", default="oracle_betting")
    p.add_argument("--policy-run-name", default="tdc22_predictions")
    p.add_argument("--value-run-name", default="tdc22_oof")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--budgets", nargs="*", type=float, default=None)
    p.add_argument("--epsilons", nargs="*", type=float, default=None)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--max-workers", type=int, default=48)
    return p.parse_args()


def run_one(label: str, task_type: str, seed: int, args_dict: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    args = argparse.Namespace(**args_dict)
    oof = read_oof(args.value_run_name, label, seed)
    scale = 1.0 if task_type == "classification" else regression_scale(oof)
    frames: dict[str, pd.DataFrame] = {}
    candidates: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("valid", "test"):
        frame, f0, expert = aligned_split(args.policy_run_name, label, seed, split_name)
        frames[split_name] = frame
        candidates[split_name] = make_oracle_candidates(frame, f0, expert, task_type, scale, args.budgets)
    diagnostics = {"oof_value_spearman": np.nan, "oof_n": len(oof), "oof_delta_mean": float(oof["delta_loss"].mean())}
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for epsilon in args.epsilons:
        selected, detail = certify(candidates["valid"], epsilon, args.delta, "betting_fixed_sequence")
        detail.insert(0, "task", label)
        detail.insert(1, "task_type", task_type)
        detail.insert(2, "seed", seed)
        detail.insert(3, "method", METHOD)
        detail.insert(4, "acquisition_family", "label_aware_oracle")
        detail["oracle_label_use"] = True
        detail["formal_guarantee_valid"] = False
        details.extend(detail.to_dict("records"))
        row = evaluate(label, task_type, seed, epsilon, args.delta, METHOD, "label_aware_oracle", "betting_fixed_sequence_diagnostic", selected, candidates["valid"], candidates["test"], frames["test"], detail, diagnostics)
        row.update(oracle_label_use=True, formal_guarantee_valid=False)
        rows.append(row)
    return rows, details


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    args.seeds = [int(x) for x in (args.seeds or cfg.get("seeds") or DEFAULT_SEEDS)]
    args.budgets = [float(x) for x in (args.budgets or DEFAULT_BUDGETS)]
    args.epsilons = [float(x) for x in (args.epsilons or DEFAULT_EPSILONS)]
    filt = set(args.tasks or [])
    tasks = [(task_label(t), str(t.get("type", "regression"))) for t in cfg.get("tasks", []) if not filt or task_label(t) in filt]
    ensure_dirs()
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    args_dict = vars(args).copy()
    workers = min(args.max_workers, len(tasks) * len(args.seeds), max(1, (os.cpu_count() or 64) - 30))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, label, task_type, seed, args_dict): (label, seed) for label, task_type in tasks for seed in args.seeds}
        for future in as_completed(futures):
            one_rows, one_details = future.result()
            rows.extend(one_rows)
            details.extend(one_details)
    raw = pd.DataFrame(rows).sort_values(["epsilon", "task", "seed"]).reset_index(drop=True)
    detail = pd.DataFrame(details).sort_values(["epsilon", "task", "seed", "candidate_index"]).reset_index(drop=True)
    by_seed = summarize_by_seed(raw)
    main_table = summarize_main(by_seed)
    by_task = summarize_tasks(raw)
    prefix = Path("reports/tables") / f"table_{args.run_name}"
    write_table(raw, Path(str(prefix) + ".csv"))
    write_table(detail, Path(str(prefix) + "_candidate_tests.csv"))
    write_table(main_table, Path(str(prefix) + "_main.csv"))
    write_table(by_task, Path(str(prefix) + "_by_task.csv"))
    report = Path("reports") / f"{args.run_name}_analysis.md"
    report.write_text("# cached Oracle + Betting Diagnostic\n\nThis label-aware oracle uses true split labels for ranking. It is non-deployable, has no formal guarantee, and is only a same-certifier routing-headroom diagnostic.\n\n" + main_table.to_markdown(index=False) + "\n", encoding="utf-8")
    write_json(Path("artifacts") / args.run_name / "summary.json", {"status": "ok", "oracle_label_use": True, "formal_guarantee_valid": False, "rows": len(raw), "report": str(report)})
    print(main_table.to_string(index=False))


if __name__ == "__main__":
    main()
