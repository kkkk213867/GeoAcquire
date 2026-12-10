from __future__ import annotations

import argparse
import json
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

from experiments.oof_utilities import (  # noqa: E402
    VALUE_FEATURES,
    bounded_losses,
    descriptor_features,
    make_scaffold_folds,
)
from experiments.fit_value_router import (  # noqa: E402
    budget_threshold,
    cv_value_predictions,
    fit_value_model,
    load_value_oof,
    regression_scale,
)
from geoacquire.metrics import classification_metrics, regression_metrics  # noqa: E402
from geoacquire.tdc_io import load_task, task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, set_seed, write_json  # noqa: E402


REGRESSION = "regression"
CLASSIFICATION = "classification"
DEFAULT_TASKS = ["ESOL", "FreeSolv", "Lipophilicity", "TDC_AqSolDB", "TDC_BBB", "QMugs_dipole"]
DEFAULT_SEEDS = [2027, 2039, 2053]
DEFAULT_BUDGETS = [0.0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0]
DEFAULT_EPSILONS = [0.0, 0.01, 0.02, 0.05, 0.10]
METHODS = ["Naive_Empirical", "CRC_Unadjusted", "Bonferroni_LTT", "Holm_LTT", "FixedSequence_LTT"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dev6.yaml")
    p.add_argument("--run-name", default="risk_utilities_dev6")
    p.add_argument("--policy-run-name", default="dev6_predictions")
    p.add_argument("--value-run-name", default="dev6_oof")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--budgets", nargs="*", type=float, default=None)
    p.add_argument("--epsilons", nargs="*", type=float, default=None)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--calibration-source", choices=["valid", "test_split"], default="valid")
    p.add_argument("--calibration-frac", type=float, default=0.5)
    p.add_argument("--split-mode", choices=["scaffold", "random"], default="scaffold")
    p.add_argument("--ecfp-radius", type=int, default=2)
    p.add_argument("--ecfp-bits", type=int, default=2048)
    p.add_argument("--lgbm-n-jobs", type=int, default=4)
    p.add_argument("--value-trees", type=int, default=400)
    p.add_argument("--value-learning-rate", type=float, default=0.03)
    p.add_argument("--value-num-leaves", type=int, default=31)
    p.add_argument("--value-min-child-samples", type=int, default=10)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--smoke-n", type=int, default=None)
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


def load_clean_splits(cfg: dict[str, Any], task_spec: dict[str, Any], args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    split = load_task(
        task_spec,
        cache=cfg.get("tdc_cache", "data/cache/tdc"),
        external_cache=cfg.get("external_cache", "data/cache/external"),
        seed=int(cfg.get("seed", 2027)),
    )
    task_type = str(task_spec.get("type", REGRESSION))
    return {name: clean_split(df, task_type, args.smoke_n) for name, df in split.items()}


def load_prediction(policy_run_name: str, backend: str, label: str, seed: int, split_name: str, expected: pd.DataFrame) -> np.ndarray:
    path = Path("artifacts") / policy_run_name / f"{backend}_predictions" / f"{label}_seed_{seed}_{split_name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    df = pd.read_csv(path)
    if len(df) != len(expected):
        raise RuntimeError(f"{path} has {len(df)} rows, expected {len(expected)}")
    if not df["smiles"].astype(str).reset_index(drop=True).equals(expected["smiles"].astype(str).reset_index(drop=True)):
        raise RuntimeError(f"SMILES order mismatch for {path}")
    return df["y_pred"].to_numpy(dtype=float)


def cal_eval_indices(test_df: pd.DataFrame, args: argparse.Namespace, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(test_df)
    if n < 4:
        raise RuntimeError("Need at least four test rows for calibration/evaluation split")
    target = int(round(float(args.calibration_frac) * n))
    target = min(max(1, target), n - 1)
    if args.split_mode == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        cal = np.sort(perm[:target])
        ev = np.sort(perm[target:])
        return cal.astype(int), ev.astype(int)
    frame = pd.DataFrame({"proper_row_id": np.arange(n, dtype=int), "smiles": test_df["smiles"].astype(str), "y": 0.0})
    folds = make_scaffold_folds(frame, 2, seed)
    cal = np.asarray(folds[0], dtype=int)
    ev = np.asarray(sorted(set(range(n)) - set(int(i) for i in cal)), dtype=int)
    if len(cal) == 0 or len(ev) == 0:
        return cal_eval_indices(test_df, argparse.Namespace(**{**vars(args), "split_mode": "random"}), seed)
    return np.sort(cal), np.sort(ev)


def hoeffding_pvalue(mean_diff: float, n: int, epsilon: float, width: float = 2.0) -> float:
    if mean_diff >= epsilon:
        return 1.0
    t = float(epsilon - mean_diff)
    return float(min(1.0, np.exp(-2.0 * n * t * t / (width * width))))


def hoeffding_ucb(mean_diff: float, n: int, alpha: float, width: float = 2.0) -> float:
    alpha = max(min(float(alpha), 1.0 - 1.0e-12), 1.0e-12)
    return float(mean_diff + width * np.sqrt(np.log(1.0 / alpha) / (2.0 * n)))


def holm_rejections(pvals: np.ndarray, delta: float) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    rejected = np.zeros(m, dtype=bool)
    for rank, idx in enumerate(order):
        if pvals[idx] <= delta / float(m - rank):
            rejected[idx] = True
        else:
            break
    return rejected


def fixed_sequence_rejections(pvals: np.ndarray, costs: np.ndarray, delta: float) -> np.ndarray:
    order = np.argsort(costs)[::-1]
    rejected = np.zeros(len(pvals), dtype=bool)
    for idx in order:
        if pvals[idx] <= delta:
            rejected[idx] = True
        else:
            break
    return rejected


def choose_lowest_cost(certified: np.ndarray, costs: np.ndarray) -> int:
    idx = np.flatnonzero(certified)
    if len(idx) == 0:
        return int(np.argmax(costs))
    return int(idx[np.argmin(costs[idx])])


def primary_metrics(task_type: str, y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return classification_metrics(y.astype(int), pred.astype(float)) if task_type == CLASSIFICATION else regression_metrics(y.astype(float), pred.astype(float))


def build_candidates(
    label: str,
    task_type: str,
    seed: int,
    test_df: pd.DataFrame,
    f0_pred: np.ndarray,
    scage_pred: np.ndarray,
    train_df: pd.DataFrame,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    scale = 1.0 if task_type == CLASSIFICATION else regression_scale(train_df)
    y = test_df["y"].to_numpy(dtype=int if task_type == CLASSIFICATION else float)
    f0_loss = bounded_losses(task_type, y, f0_pred, scale)
    scage_loss = bounded_losses(task_type, y, scage_pred, scale)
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
    oof_value_pred = cv_value_predictions(oof_df, args, int(seed))
    value_model = fit_value_model(x_oof, y_oof, int(seed) + 707, args)
    value_features = descriptor_features(test_df["smiles"].astype(str).tolist(), f0_pred, task_type)
    pred_value = value_model.predict(value_features[VALUE_FEATURES].to_numpy(dtype=np.float32))
    candidates: list[dict[str, Any]] = [
        {
            "policy": "Always_F0",
            "budget_target": 0.0,
            "route": np.zeros(len(test_df), dtype=bool),
            "pred": f0_pred,
            "loss": f0_loss,
            "cost": 0.0,
            "full_cost": 0.0,
        }
    ]
    for budget in args.budgets or DEFAULT_BUDGETS:
        budget = float(budget)
        threshold = budget_threshold(oof_value_pred, budget)
        route = pred_value >= threshold
        pred = np.where(route, scage_pred, f0_pred)
        candidates.append(
            {
                "policy": f"Budget_{budget:.2f}",
                "budget_target": budget,
                "threshold_from_oof": float(threshold) if np.isfinite(threshold) else threshold,
                "route": route,
                "pred": pred,
                "loss": bounded_losses(task_type, y, pred, scale),
                "cost": float(np.mean(route)),
                "full_cost": float(np.mean(route)),
            }
        )
    candidates.append(
        {
            "policy": "Always_SCAGE",
            "budget_target": 1.0,
            "route": np.ones(len(test_df), dtype=bool),
            "pred": scage_pred,
            "loss": scage_loss,
            "cost": 1.0,
            "full_cost": 1.0,
        }
    )
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for cand in candidates:
        key = str(cand["policy"])
        if key in seen:
            continue
        seen.add(key)
        cand["reference_loss"] = scage_loss
        cand["f0_loss"] = f0_loss
        cand["oof_delta_mean"] = float(np.mean(y_oof))
        cand["oof_value_pred_mean"] = float(np.mean(oof_value_pred))
        unique.append(cand)
    return unique


def subset_candidates(candidates: list[dict[str, Any]], indices: np.ndarray) -> list[dict[str, Any]]:
    idx = np.asarray(indices, dtype=int)
    out: list[dict[str, Any]] = []
    for cand in candidates:
        sub = dict(cand)
        for key in ["route", "pred", "loss", "reference_loss", "f0_loss"]:
            sub[key] = np.asarray(cand[key])[idx]
        sub["cost"] = float(np.mean(sub["route"])) if len(idx) else float("nan")
        sub["full_cost"] = float(cand.get("full_cost", cand.get("cost", np.nan)))
        out.append(sub)
    return out


def certify_candidates(candidates: list[dict[str, Any]], cal_idx: np.ndarray, epsilon: float, delta: float, method: str) -> tuple[int, pd.DataFrame]:
    rows = []
    pvals = []
    costs = []
    for i, cand in enumerate(candidates):
        diff = cand["loss"][cal_idx] - cand["reference_loss"][cal_idx]
        mean_diff = float(np.mean(diff))
        if cand["policy"] == "Always_SCAGE":
            pval = 0.0
            ucb = 0.0
        else:
            pval = hoeffding_pvalue(mean_diff, len(cal_idx), float(epsilon))
            ucb = hoeffding_ucb(mean_diff, len(cal_idx), float(delta))
        pvals.append(pval)
        costs.append(float(cand["cost"]))
        rows.append(
            {
                "candidate_index": int(i),
                "policy": str(cand["policy"]),
                "budget_target": float(cand["budget_target"]),
                "cost_fraction_cal": float(cand["cost"]),
                "cost_fraction_full": float(cand.get("full_cost", cand["cost"])),
                "cal_excess_loss_mean": mean_diff,
                "pvalue": float(pval),
                "ucb_delta_unadjusted": float(ucb),
            }
        )
    pvals_arr = np.asarray(pvals, dtype=float)
    costs_arr = np.asarray(costs, dtype=float)
    m = len(candidates)
    if method == "Naive_Empirical":
        certified = np.asarray([row["cal_excess_loss_mean"] <= epsilon for row in rows], dtype=bool)
    elif method == "CRC_Unadjusted":
        certified = np.asarray([row["ucb_delta_unadjusted"] <= epsilon for row in rows], dtype=bool)
    elif method == "Bonferroni_LTT":
        certified = pvals_arr <= float(delta) / float(m)
    elif method == "Holm_LTT":
        certified = holm_rejections(pvals_arr, float(delta))
    elif method == "FixedSequence_LTT":
        certified = fixed_sequence_rejections(pvals_arr, costs_arr, float(delta))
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


def evaluate_selection(
    label: str,
    task_type: str,
    seed: int,
    epsilon: float,
    delta: float,
    method: str,
    selected: int,
    cal_candidates: list[dict[str, Any]],
    eval_candidates: list[dict[str, Any]],
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    detail: pd.DataFrame,
    calibration_source: str,
) -> dict[str, Any]:
    cal_cand = cal_candidates[selected]
    cand = eval_candidates[selected]
    y_eval = eval_df["y"].to_numpy(dtype=int if task_type == CLASSIFICATION else float)
    pred_eval = cand["pred"]
    f0_pred = next(c["pred"] for c in eval_candidates if c["policy"] == "Always_F0")
    scage_pred = next(c["pred"] for c in eval_candidates if c["policy"] == "Always_SCAGE")
    f0_loss = cand["f0_loss"]
    scage_loss = cand["reference_loss"]
    policy_loss = cand["loss"]
    excess = policy_loss - scage_loss
    pmet = primary_metrics(task_type, y_eval, pred_eval)
    f0met = primary_metrics(task_type, y_eval, f0_pred)
    scagemet = primary_metrics(task_type, y_eval, scage_pred)
    primary = "auroc" if task_type == CLASSIFICATION else "spearman"
    selected_detail = detail[detail["selected"]].iloc[0]
    return {
        "task": label,
        "task_type": task_type,
        "seed": int(seed),
        "epsilon": float(epsilon),
        "delta": float(delta),
        "calibration_source": calibration_source,
        "method": method,
        "selected_policy": str(cand["policy"]),
        "selected_budget_target": float(cand["budget_target"]),
        "selected_cost_fraction_cal": float(cal_cand["cost"]),
        "selected_cost_fraction_full": float(cand["cost"]),
        "eval_cost_fraction": float(cand["cost"]),
        "cal_n": int(len(cal_df)),
        "eval_n": int(len(eval_df)),
        "certified_candidate_count": int(detail["certified"].sum()),
        "cal_excess_loss_mean": float(selected_detail["cal_excess_loss_mean"]),
        "selected_pvalue": float(selected_detail["pvalue"]),
        "eval_policy_loss_mean": float(np.mean(policy_loss)),
        "eval_f0_loss_mean": float(np.mean(f0_loss)),
        "eval_scage_loss_mean": float(np.mean(scage_loss)),
        "eval_excess_loss_vs_scage": float(np.mean(excess)),
        "eval_loss_delta_vs_f0": float(np.mean(f0_loss) - np.mean(policy_loss)),
        "eval_violation": bool(np.mean(excess) > float(epsilon)),
        "eval_cost_saving_vs_scage": float(1.0 - cand["cost"]),
        "primary_metric": primary,
        "eval_policy_primary": float(pmet.get(primary, np.nan)),
        "eval_f0_primary": float(f0met.get(primary, np.nan)),
        "eval_scage_primary": float(scagemet.get(primary, np.nan)),
        "eval_policy_primary_delta_vs_f0": float(pmet.get(primary, np.nan) - f0met.get(primary, np.nan)),
        "eval_policy_primary_regret_vs_scage": float(scagemet.get(primary, np.nan) - pmet.get(primary, np.nan)),
        "oof_delta_mean": float(cand.get("oof_delta_mean", np.nan)),
        "oof_value_pred_mean": float(cand.get("oof_value_pred_mean", np.nan)),
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["calibration_source", "task", "task_type", "epsilon", "method"]
    metric_cols = [
        c
        for c in df.columns
        if c not in key_cols + ["seed", "selected_policy", "primary_metric"]
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    out = df.groupby(key_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    out.columns = ["_".join([str(x) for x in c if str(x)]) if isinstance(c, tuple) else str(c) for c in out.columns]
    first = df.groupby(key_cols, dropna=False).agg(
        selected_policy_mode=("selected_policy", lambda x: x.value_counts().index[0]),
        primary_metric=("primary_metric", "first"),
        violation_rate=("eval_violation", "mean"),
    ).reset_index()
    out = out.merge(first, on=key_cols, how="left")
    return out.sort_values(["task", "epsilon", "method"]).reset_index(drop=True)


def method_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in df.groupby("method", dropna=False):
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


def write_report(run_name: str, raw: pd.DataFrame, summary_df: pd.DataFrame, method_df: pd.DataFrame) -> None:
    sources = ", ".join(sorted(str(x) for x in raw["calibration_source"].dropna().unique()))
    display = summary_df[
        [
            "calibration_source",
            "task",
            "primary_metric",
            "epsilon",
            "method",
            "selected_policy_mode",
            "selected_cost_fraction_full_mean",
            "eval_cost_saving_vs_scage_mean",
            "eval_excess_loss_vs_scage_mean",
            "violation_rate",
            "eval_loss_delta_vs_f0_mean",
            "eval_policy_primary_mean",
            "eval_policy_primary_delta_vs_f0_mean",
        ]
    ].copy()
    keep_methods = ["Naive_Empirical", "Bonferroni_LTT", "Holm_LTT", "FixedSequence_LTT"]
    display = display[display["method"].isin(keep_methods) & display["epsilon"].isin([0.0, 0.02, 0.05])].copy()
    for col in display.columns:
        if pd.api.types.is_numeric_dtype(display[col]):
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    mdisp = method_df.copy()
    for col in mdisp.columns:
        if pd.api.types.is_numeric_dtype(mdisp[col]):
            mdisp[col] = mdisp[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    ltt = raw[raw["method"].astype(str).str.endswith("LTT")].copy()
    ltt_cheaper = int((ltt.groupby(["task", "epsilon"])["selected_cost_fraction_full"].mean() < 0.999).sum()) if len(ltt) else 0
    ltt_pairs = int(ltt.groupby(["task", "epsilon"]).ngroups) if len(ltt) else 0
    ltt_viol = float(ltt["eval_violation"].mean()) if len(ltt) else float("nan")
    naive_viol = float(raw[raw["method"].eq("Naive_Empirical")]["eval_violation"].mean())
    best_eps = summary_df[
        (summary_df["method"].eq("Holm_LTT"))
        & (summary_df["violation_rate"] <= 0.05)
        & (summary_df["selected_cost_fraction_full_mean"] < 0.999)
    ].copy()
    lines = [
        "# cached LTT Risk-Cost on Molecular Splits",
        "",
        "## Protocol",
        "",
        f"- Data: calibration source(s) = {sources}; valid mode certifies on the GeoAcquire validation split and evaluates on the official test split.",
        "- The optional test_split mode partitions the official test split into scaffold calibration and scaffold evaluation subsets for audit only.",
        "- Risk target: paired bounded-loss excess over Always-SCAGE must be <= epsilon.",
        "- Candidate policies: Always-F0, fixed-budget value routers, and Always-SCAGE fallback.",
        "- LTT uses Hoeffding p-values for bounded paired excess losses; Always-SCAGE is a deterministic certified fallback.",
        "- Evaluation reports cost, bounded-risk excess, violation, and the task primary metric on the held-out evaluation subset.",
        "",
        "## Method Summary",
        "",
        mdisp.to_markdown(index=False),
        "",
        "## Main Display",
        "",
        display.to_markdown(index=False),
        "",
        "## Holm-LTT Certified Cheaper Points",
        "",
        best_eps[
            [
                "calibration_source",
                "task",
                "epsilon",
                "selected_policy_mode",
                "selected_cost_fraction_full_mean",
                "eval_cost_saving_vs_scage_mean",
                "eval_excess_loss_vs_scage_mean",
                "violation_rate",
                "eval_policy_primary_mean",
            ]
        ].to_markdown(index=False) if len(best_eps) else "No cheaper Holm-LTT point met the evaluation violation screen.",
        "",
        "## Key Findings",
        "",
        f"1. LTT methods select a cheaper-than-SCAGE policy in {ltt_cheaper}/{ltt_pairs} task-epsilon pairs.",
        f"2. Mean evaluation violation rate across LTT rows is {ltt_viol:.4f}; naive empirical selection is {naive_viol:.4f}.",
        "3. Epsilon=0 is intentionally hard with this calibration size; positive epsilon values reveal the practical cost-risk frontier.",
        "4. This table is the first molecular LTT certification pass; cached must repeat random calibration/evaluation splits before final guarantee language.",
    ]
    Path("reports", f"{run_name}_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    split_seed = int(cfg.get("seed", 2027))
    set_seed(split_seed)
    args.budgets = args.budgets or DEFAULT_BUDGETS
    epsilons = args.epsilons or DEFAULT_EPSILONS
    seeds = args.seeds or [int(s) for s in cfg.get("seeds", DEFAULT_SEEDS)]
    tasks = selected_tasks(cfg, set(args.tasks or DEFAULT_TASKS))
    ensure_dirs("reports/tables", Path("artifacts") / args.run_name)
    raw_rows: list[dict[str, Any]] = []
    detail_rows: list[pd.DataFrame] = []
    for task_spec in tasks:
        label = task_label(task_spec)
        task_type = str(task_spec.get("type", REGRESSION))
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
                for method in METHODS:
                    selected, detail = certify_candidates(cal_candidates, cal_idx_all, float(epsilon), float(args.delta), method)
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
    raw = pd.DataFrame(raw_rows).sort_values(["calibration_source", "task", "seed", "epsilon", "method"]).reset_index(drop=True)
    detail_df = pd.concat(detail_rows, ignore_index=True) if detail_rows else pd.DataFrame()
    summary_df = summarize(raw)
    method_df = method_summary(raw)
    stem = f"table_{args.run_name}"
    raw.to_csv(Path("reports/tables") / f"{stem}.csv", index=False)
    Path("reports/tables", f"{stem}.md").write_text(raw.to_markdown(index=False), encoding="utf-8")
    summary_df.to_csv(Path("reports/tables") / f"{stem}_summary.csv", index=False)
    Path("reports/tables", f"{stem}_summary.md").write_text(summary_df.to_markdown(index=False), encoding="utf-8")
    method_df.to_csv(Path("reports/tables") / f"{stem}_method_summary.csv", index=False)
    Path("reports/tables", f"{stem}_method_summary.md").write_text(method_df.to_markdown(index=False), encoding="utf-8")
    detail_df.to_csv(Path("reports/tables") / f"{stem}_candidate_tests.csv", index=False)
    Path("reports/tables", f"{stem}_candidate_tests.md").write_text(detail_df.to_markdown(index=False), encoding="utf-8")
    write_report(args.run_name, raw, summary_df, method_df)
    write_json(
        Path("artifacts") / args.run_name / "summary.json",
        {
            "run_name": args.run_name,
            "policy_run_name": args.policy_run_name,
            "value_run_name": args.value_run_name,
            "tasks": [task_label(t) for t in tasks],
            "seeds": [int(s) for s in seeds],
            "budgets": [float(x) for x in args.budgets],
            "epsilons": [float(x) for x in epsilons],
            "delta": float(args.delta),
            "calibration_source": args.calibration_source,
            "split_mode": args.split_mode,
            "calibration_frac": float(args.calibration_frac),
            "raw_rows": int(len(raw)),
            "candidate_test_rows": int(len(detail_df)),
            "report": str(Path("reports") / f"{args.run_name}_analysis.md"),
            "summary_table": str(Path("reports/tables") / f"{stem}_summary.csv"),
        },
    )
    print(method_df.to_markdown(index=False))


if __name__ == "__main__":
    main()
