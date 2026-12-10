#!/usr/bin/env python3
"""Measure real end-to-end GeoAcquire latency on a representative Dev6 task."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCAGE_ROOT = ROOT / "external" / "scage"
for path in [ROOT, SRC, SCAGE_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.train_geometry_expert import (  # noqa: E402
    CLASSIFICATION,
    make_model,
    normalize_regression_labels,
    predict as predict_scage,
    process_one,
    split_rows,
)
from experiments.oof_utilities import VALUE_FEATURES, descriptor_features  # noqa: E402
from experiments.fit_value_router import (  # noqa: E402
    budget_threshold,
    cv_value_predictions,
    fit_value_model,
)
from geoacquire.chem import morgan_features  # noqa: E402
from geoacquire.tdc_io import task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dev6.yaml")
    parser.add_argument("--run-name", default="runtime_benchmark")
    parser.add_argument("--task", default="TDC_AqSolDB")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--budget", type=float, default=0.28)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sample-n", type=int, default=0, help="0 uses the complete official test split")
    parser.add_argument("--conformer-workers", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--policy-run-name", default="dev6_predictions")
    parser.add_argument("--value-run-name", default="dev6_oof")
    parser.add_argument("--scage-run-name", default="scage_pretrained")
    parser.add_argument("--ecfp-radius", type=int, default=2)
    parser.add_argument("--ecfp-bits", type=int, default=2048)
    parser.add_argument("--lgbm-n-jobs", type=int, default=16)
    parser.add_argument("--value-trees", type=int, default=400)
    parser.add_argument("--value-learning-rate", type=float, default=0.03)
    parser.add_argument("--value-num-leaves", type=int, default=31)
    parser.add_argument("--value-min-child-samples", type=int, default=10)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def select_task(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    for spec in cfg.get("tasks", []):
        if task_label(spec) == name or str(spec.get("name")) == name:
            return dict(spec)
    raise RuntimeError(f"Unknown task: {name}")


def fit_f0(train: pd.DataFrame, task_type: str, seed: int, cfg: dict[str, Any], args: argparse.Namespace):
    x = morgan_features(train["smiles"].astype(str).tolist(), radius=args.ecfp_radius, n_bits=args.ecfp_bits)
    y = train["y"].to_numpy()
    params = dict(cfg.get("model", {}))
    params.pop("early_stopping_rounds", None)
    params.update(random_state=seed, n_jobs=args.lgbm_n_jobs, verbose=-1)
    model = LGBMClassifier(**params) if task_type == CLASSIFICATION else LGBMRegressor(**params)
    model.fit(x, y.astype(int) if task_type == CLASSIFICATION else y.astype(float))
    return model


def f0_predict(model, task_type: str, smiles: list[str], args: argparse.Namespace) -> np.ndarray:
    features = morgan_features(smiles, radius=args.ecfp_radius, n_bits=args.ecfp_bits)
    if task_type == CLASSIFICATION:
        return model.predict_proba(features)[:, 1].astype(float)
    return model.predict(features).astype(float)


def fit_router(label: str, seed: int, args: argparse.Namespace):
    path = Path("data/value_labels") / args.value_run_name / f"{label}_seed_{seed}_oof.csv"
    oof = pd.read_csv(path)
    columns = [f"valuefeat_{name}" for name in VALUE_FEATURES]
    x = (
        oof[columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    y = pd.to_numeric(oof["delta_loss"], errors="coerce").to_numpy(dtype=float)
    cv_score = cv_value_predictions(oof, args, seed)
    threshold = budget_threshold(cv_score, args.budget)
    return fit_value_model(x, y, seed + 707, args), float(threshold), oof


def load_scage(label: str, seed: int, task_type: str, args: argparse.Namespace, device: torch.device):
    checkpoint_path = Path("checkpoints") / args.scage_run_name / f"{label}_seed_{seed}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_args = argparse.Namespace(**dict(checkpoint.get("args", {})))
    model = make_model(model_args).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, float(checkpoint.get("y_mean", 0.0)), float(checkpoint.get("y_std", 1.0))


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def prepare_rows(pool: ProcessPoolExecutor, raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(pool.map(process_one, raw_rows, chunksize=1))
    return [row for row in rows if row is not None]


def inference_time(
    model: torch.nn.Module,
    rows: list[dict[str, Any]],
    task_type: str,
    device: torch.device,
    batch_size: int,
    y_mean: float,
    y_std: float,
) -> float:
    if not rows:
        return 0.0
    pred_rows = normalize_regression_labels(rows, y_mean, y_std) if task_type != CLASSIFICATION else [copy.deepcopy(row) for row in rows]
    synchronize(device)
    start = time.perf_counter()
    predict_scage(model, pred_rows, task_type, device, batch_size, y_mean, y_std)
    synchronize(device)
    return time.perf_counter() - start


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "f0_feature_predict_s", "router_s", "all_conformer_s", "all_scage_inference_s",
        "selected_conformer_s", "selected_scage_inference_s", "always_scage_total_s",
        "geoacquire_total_s", "time_saving", "route_fraction",
    ]
    rows = []
    for metric in metrics:
        values = pd.to_numeric(raw[metric], errors="coerce")
        rows.append(
            {
                "metric": metric,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "min": float(values.min()),
                "max": float(values.max()),
                "repeats": int(values.notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    path.with_suffix(".md").write_text(frame.to_markdown(index=False) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    task_spec = select_task(cfg, args.task)
    label = task_label(task_spec)
    task_type = str(task_spec.get("type", "regression"))
    splits = split_rows(cfg, task_spec)
    train = splits["train"].reset_index(drop=True)
    test = splits["test"].reset_index(drop=True)
    if args.sample_n > 0 and len(test) > args.sample_n:
        test = test.sample(args.sample_n, random_state=args.seed).sort_index().reset_index(drop=True)
    test_rows = [
        {"smiles": str(row.smiles), "y": float(row.y), "row_id": int(i), "split": "test"}
        for i, row in enumerate(test.itertuples(index=False))
    ]
    smiles = test["smiles"].astype(str).tolist()

    # One-time training/model loading is excluded from serving latency.
    f0_model = fit_f0(train, task_type, args.seed, cfg, args)
    router, threshold, _ = fit_router(label, args.seed, args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the SCAGE timing benchmark")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    scage_model, y_mean, y_std = load_scage(label, args.seed, task_type, args, device)

    # Warm model kernels and worker processes without reusing any timed conformers.
    with Path("artifacts", args.scage_run_name, "data", f"{label}.pkl").open("rb") as handle:
        cached = pickle.load(handle)["test"]
    inference_time(scage_model, cached[: min(64, len(cached))], task_type, device, args.batch_size, y_mean, y_std)

    results = []
    workers = min(args.conformer_workers, max(1, (os.cpu_count() or 64) - 30))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(process_one, test_rows[: min(workers, len(test_rows))], chunksize=1))
        for repeat in range(args.repeats):
            start = time.perf_counter()
            f0_pred = f0_predict(f0_model, task_type, smiles, args)
            f0_time = time.perf_counter() - start

            start = time.perf_counter()
            value_features = descriptor_features(smiles, f0_pred, task_type)
            value_score = router.predict(value_features[VALUE_FEATURES].to_numpy(dtype=np.float32))
            route = np.asarray(value_score >= threshold, dtype=bool)
            router_time = time.perf_counter() - start
            selected_raw = [row for row, chosen in zip(test_rows, route) if chosen]

            def measure_path(raw_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float, float]:
                path_start = time.perf_counter()
                prepared = prepare_rows(pool, raw_rows)
                conformer_time = time.perf_counter() - path_start
                scage_time = inference_time(
                    scage_model, prepared, task_type, device, args.batch_size, y_mean, y_std
                )
                return prepared, conformer_time, scage_time

            # Alternate execution order to avoid systematically favoring the second path.
            if repeat % 2 == 0:
                all_prepared, all_conformer_time, all_inference_time = measure_path(test_rows)
                selected_prepared, selected_conformer_time, selected_inference_time = measure_path(selected_raw)
                execution_order = "always_then_geo"
            else:
                selected_prepared, selected_conformer_time, selected_inference_time = measure_path(selected_raw)
                all_prepared, all_conformer_time, all_inference_time = measure_path(test_rows)
                execution_order = "geo_then_always"

            always_total = all_conformer_time + all_inference_time
            geo_total = f0_time + router_time + selected_conformer_time + selected_inference_time
            row = {
                "repeat": repeat,
                "execution_order": execution_order,
                "task": label,
                "seed": args.seed,
                "budget_target": args.budget,
                "n_test": len(test_rows),
                "n_routed": int(route.sum()),
                "n_all_prepared": len(all_prepared),
                "n_selected_prepared": len(selected_prepared),
                "route_fraction": float(route.mean()),
                "normalized_acquisition_saving": float(1.0 - route.mean()),
                "f0_feature_predict_s": f0_time,
                "router_s": router_time,
                "all_conformer_s": all_conformer_time,
                "all_scage_inference_s": all_inference_time,
                "selected_conformer_s": selected_conformer_time,
                "selected_scage_inference_s": selected_inference_time,
                "always_scage_total_s": always_total,
                "geoacquire_total_s": geo_total,
                "time_saving": float(1.0 - geo_total / always_total),
            }
            results.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

    raw = pd.DataFrame(results)
    summary = summarize(raw)
    ensure_dirs("reports", "reports/tables", Path("artifacts") / args.run_name)
    base = Path("reports/tables") / f"table_{args.run_name}"
    write_table(raw, base.with_suffix(".csv"))
    write_table(summary, base.with_name(base.name + "_summary.csv"))
    means = raw.mean(numeric_only=True)
    stds = raw.std(numeric_only=True, ddof=1)
    ratio_of_means_saving = float(1.0 - means["geoacquire_total_s"] / means["always_scage_total_s"])
    report = Path("reports") / f"{args.run_name}_analysis.md"
    lines = [
        "# cached Real End-to-End Acquisition Cost",
        "",
        "## Protocol",
        "",
        f"- Representative Dev6 task: {label}; seed={args.seed}; official test n={len(test)}.",
        f"- GeoAcquire budget target={args.budget:.2f}; observed route fraction={means['route_fraction']:.4f} +/- {stds['route_fraction']:.4f}.",
        f"- Hardware: CUDA device {args.gpu}; SCAGE batch size={args.batch_size}; conformer workers={workers}.",
        "- Conformer policy: SCAGE MMFF10 preprocessing, regenerated on every repeat with no conformer cache.",
        "- SCAGE weights and worker processes are warmed. One-time model training/loading is excluded from both serving paths.",
        "- Always-SCAGE includes 3D conformer generation and SCAGE inference. GeoAcquire includes F0 feature generation/prediction, router features/decision, and selected 3D generation/inference.",
        "",
        "## Results",
        "",
        summary.to_markdown(index=False),
        "",
        "## End-to-End Saving",
        "",
        f"- Always-SCAGE: {means['always_scage_total_s']:.4f} +/- {stds['always_scage_total_s']:.4f} s.",
        f"- GeoAcquire-Full: {means['geoacquire_total_s']:.4f} +/- {stds['geoacquire_total_s']:.4f} s.",
        f"- Real time saving (ratio of mean totals): {100.0 * ratio_of_means_saving:.2f}%.",
        f"- Per-repeat time saving: {100.0 * means['time_saving']:.2f}% +/- {100.0 * stds['time_saving']:.2f}%.",
        f"- Normalized acquisition-count saving: {100.0 * means['normalized_acquisition_saving']:.2f}%.",
        "",
        "All timing values were measured in this run; none are copied from an original paper.",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        Path("artifacts") / args.run_name / "summary.json",
        {
            "run_name": args.run_name,
            "task": label,
            "seed": args.seed,
            "repeats": args.repeats,
            "n_test": len(test),
            "budget": args.budget,
            "mean_time_saving": float(means["time_saving"]),
            "std_time_saving": float(stds["time_saving"]),
            "ratio_of_means_time_saving": ratio_of_means_saving,
            "report": str(report),
        },
    )
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
