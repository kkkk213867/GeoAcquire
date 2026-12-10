from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCAGE_ROOT = ROOT / "external" / "scage"
for path in [ROOT, SRC, SCAGE_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.train_geometry_expert import (  # noqa: E402
    CLASSIFICATION,
    REGRESSION,
    ScageListDataset,
    compute_loss,
    freeze_encoder_layers,
    load_pretrained_weights,
    loader,
    make_model,
    metric_dict,
    move_batch,
    normalize_regression_labels,
    predict,
    prepare_task,
)
from experiments.oof_utilities import (  # noqa: E402
    aggregate_task_seed,
    bounded_losses,
    descriptor_features,
    fit_predict_f0,
    make_scaffold_folds,
    metric_row,
    summarize_labels,
    zero_one_loss,
)
from geoacquire.tdc_io import task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, set_seed, write_json  # noqa: E402


DEFAULT_TASKS = ["ESOL", "FreeSolv", "Lipophilicity", "QMugs_dipole", "TDC_AqSolDB", "TDC_BBB"]
DEFAULT_SEEDS = [2027, 2039, 2053]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dev6.yaml")
    p.add_argument("--run-name", default="dev6_oof")
    p.add_argument("--source-run-name", default="scage_pretrained")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--gpus", nargs="*", type=int, default=None)
    p.add_argument("--max-parallel", type=int, default=None)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--embedding-dim", type=int, default=512)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--num-kernel", type=int, default=128)
    p.add_argument("--aux-weight", type=float, default=0.1)
    p.add_argument("--pretrained-path", default="external/scage/weights/pretrain/pretrain.pth")
    p.add_argument("--freeze-layers", type=int, default=0)
    p.add_argument("--torch-num-threads", type=int, default=int(os.environ.get("TORCH_NUM_THREADS", "24")))
    p.add_argument("--max-workers", type=int, default=96)
    p.add_argument("--ecfp-radius", type=int, default=2)
    p.add_argument("--ecfp-bits", type=int, default=2048)
    p.add_argument("--lgbm-n-jobs", type=int, default=4)
    p.add_argument("--smoke-n", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--force-prepare", action="store_true")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--task", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def selected_tasks(cfg: dict[str, Any], names: set[str] | None) -> list[dict[str, Any]]:
    out = []
    for task in cfg.get("tasks", []):
        label = task_label(task)
        if names and label not in names and str(task.get("name")) not in names:
            continue
        out.append(dict(task))
    return out


def load_scage_splits(cfg: dict[str, Any], task_spec: dict[str, Any], args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    label = task_label(task_spec)
    path = Path("artifacts") / args.source_run_name / "data" / f"{label}.pkl"
    if not path.exists() or args.force_prepare:
        prepare_task(cfg, task_spec, args.source_run_name, int(args.max_workers), force=bool(args.force_prepare))
    with path.open("rb") as f:
        splits: dict[str, list[dict[str, Any]]] = pickle.load(f)
    if args.smoke_n is not None:
        splits = {k: v[: int(args.smoke_n)] for k, v in splits.items()}
    return splits


def rows_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "proper_row_id": np.arange(len(rows), dtype=int),
            "smiles": [str(r.get("smiles", "")) for r in rows],
            "y": [float(np.asarray(r["label"]).reshape(-1)[0]) for r in rows],
        }
    )


def split_train_valid(train_idx: np.ndarray, y: np.ndarray, task_type: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    val_size = min(max(1, int(round(0.15 * len(train_idx)))), max(1, len(train_idx) - 1))
    train_y = y[train_idx]
    strat = train_y.astype(int) if task_type == CLASSIFICATION and len(np.unique(train_y.astype(int))) > 1 else None
    try:
        return train_test_split(train_idx, test_size=val_size, random_state=seed, stratify=strat)
    except Exception:
        return train_test_split(train_idx, test_size=val_size, random_state=seed)


def train_predict_scage(
    rows: list[dict[str, Any]],
    train_idx: np.ndarray,
    hold_idx: np.ndarray,
    task_type: str,
    seed: int,
    fold: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    if args.torch_num_threads > 0:
        torch.set_num_threads(int(args.torch_num_threads))
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and int(args.gpu) >= 0:
        torch.cuda.set_device(int(args.gpu))
        device = torch.device(f"cuda:{int(args.gpu)}")
    else:
        device = torch.device("cpu")
    y_all = np.asarray([float(np.asarray(r["label"]).reshape(-1)[0]) for r in rows], dtype=float)
    tr_idx, val_idx = split_train_valid(train_idx, y_all, task_type, seed + fold)
    y_mean = 0.0
    y_std = 1.0
    train_rows = [copy.deepcopy(rows[int(i)]) for i in tr_idx]
    valid_rows = [copy.deepcopy(rows[int(i)]) for i in val_idx]
    hold_rows = [copy.deepcopy(rows[int(i)]) for i in hold_idx]
    if task_type == REGRESSION:
        tr_y = y_all[tr_idx]
        y_mean = float(np.mean(tr_y))
        y_std = float(np.std(tr_y))
        if y_std < 1.0e-8:
            y_std = 1.0
        train_rows = normalize_regression_labels(train_rows, y_mean, y_std)
        valid_rows = normalize_regression_labels(valid_rows, y_mean, y_std)
        hold_rows = normalize_regression_labels(hold_rows, y_mean, y_std)
    train_loader = loader(train_rows, int(args.batch_size), shuffle=True)
    model = make_model(args).to(device)
    pretrain_info = load_pretrained_weights(model, args.pretrained_path)
    frozen = freeze_encoder_layers(model, int(args.freeze_layers))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=float(args.lr), weight_decay=float(args.weight_decay))
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        losses = []
        for raw_batch in train_loader:
            batch = move_batch(raw_batch, device)
            opt.zero_grad(set_to_none=True)
            pred = model(batch)
            loss, _ = compute_loss(pred, batch, task_type, float(args.aux_weight))
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                losses.append(float(loss.detach().cpu()))
        yv, pv, _ = predict(model, valid_rows, task_type, device, int(args.batch_size), y_mean, y_std)
        metrics = metric_dict(task_type, yv, pv)
        if task_type == CLASSIFICATION:
            score = float(metrics.get("auroc", float("nan")))
            if not np.isfinite(score):
                score = -float(metrics.get("zero_one_risk", 1.0))
        else:
            score = -float(metrics.get("mae", float("inf")))
        improved = bool(np.isfinite(score) and score > best_score)
        if improved:
            best_score = score
            best_epoch = epoch
            stale = 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"), "valid_score": score, "best_score": best_score})
        if stale >= int(args.patience):
            break
    model.load_state_dict(best_state)
    model.to(device)
    y_true, y_pred, smiles = predict(model, hold_rows, task_type, device, int(args.batch_size), y_mean, y_std)
    info = {
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "epochs_ran": int(history[-1]["epoch"] if history else 0),
        "pretrained_loaded_keys": int(pretrain_info.get("pretrained_loaded_keys", 0)),
        "pretrained_total_keys": int(pretrain_info.get("pretrained_total_keys", 0)),
        "frozen_param_count": int(len(frozen)),
    }
    return y_true, y_pred, smiles, info


def run_worker(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    split_seed = int(cfg.get("seed", 2027))
    task_spec = None
    for task in cfg.get("tasks", []):
        label = task_label(task)
        if label == args.task or str(task.get("name")) == args.task:
            task_spec = dict(task)
            break
    if task_spec is None:
        raise RuntimeError(f"Unknown task {args.task}")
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
    splits = load_scage_splits(cfg, task_spec, args)
    proper_rows = splits["train"]
    frame = rows_frame(proper_rows)
    if task_type == CLASSIFICATION:
        frame["y"] = frame["y"].astype(int)
    folds = make_scaffold_folds(frame, int(args.folds), split_seed + int(args.seed))
    hold_idx = folds[int(args.fold)]
    train_idx = np.asarray(sorted(set(range(len(proper_rows))) - set(int(i) for i in hold_idx)), dtype=int)
    if len(hold_idx) == 0 or len(train_idx) == 0:
        raise RuntimeError(
            f"Empty OOF fold for {label} seed {args.seed} fold {args.fold}: "
            f"train_n={len(train_idx)} hold_n={len(hold_idx)}"
        )
    train_df = frame.iloc[train_idx].reset_index(drop=True)
    hold_df = frame.iloc[hold_idx].reset_index(drop=True)
    t0 = time.time()
    f0_pred = fit_predict_f0(train_df, hold_df, task_type, int(args.seed), args, dict(cfg.get("model", {})))
    y_true, scage_pred, smiles, scage_info = train_predict_scage(
        proper_rows,
        train_idx,
        hold_idx,
        task_type,
        int(args.seed),
        int(args.fold),
        args,
    )
    y_hold = hold_df["y"].to_numpy(dtype=int if task_type == CLASSIFICATION else float)
    if len(y_true) != len(y_hold):
        raise RuntimeError(
            f"Held-out prediction length mismatch for {label} seed {args.seed} fold {args.fold}: "
            f"pred_n={len(y_true)} hold_n={len(y_hold)}"
        )
    if task_type == CLASSIFICATION:
        scale = 1.0
        f0_loss = bounded_losses(task_type, y_hold, f0_pred, scale)
        f1_loss = bounded_losses(task_type, y_hold, scage_pred, scale)
        f0_zero_one = zero_one_loss(y_hold, f0_pred)
        f1_zero_one = zero_one_loss(y_hold, scage_pred)
    else:
        y_proper = frame["y"].to_numpy(dtype=float)
        scale = float(np.quantile(y_proper, 0.75) - np.quantile(y_proper, 0.25))
        if scale <= 1.0e-8:
            scale = float(np.max(y_proper) - np.min(y_proper) + 1.0e-6)
        f0_loss = bounded_losses(task_type, y_hold, f0_pred, scale)
        f1_loss = bounded_losses(task_type, y_hold, scage_pred, scale)
        f0_zero_one = np.full(len(y_hold), np.nan)
        f1_zero_one = np.full(len(y_hold), np.nan)
    desc = descriptor_features(hold_df["smiles"].astype(str).tolist(), f0_pred, task_type)
    out = hold_df[["proper_row_id", "smiles", "y"]].copy()
    out.insert(0, "task", label)
    out.insert(1, "task_type", task_type)
    out.insert(2, "seed", int(args.seed))
    out.insert(3, "fold", int(args.fold))
    out["f0_model"] = "ECFP_LightGBM"
    out["f1_model"] = "SCAGE_pretrained"
    out["f0_pred"] = f0_pred
    out["f1_pred"] = scage_pred
    out["f0_loss"] = f0_loss
    out["f1_loss"] = f1_loss
    out["delta_loss"] = f0_loss - f1_loss
    out["delta_positive"] = (out["delta_loss"] > 0).astype(int)
    out["f0_zero_one_loss"] = f0_zero_one
    out["f1_zero_one_loss"] = f1_zero_one
    out["delta_zero_one_loss"] = f0_zero_one - f1_zero_one
    out["regression_iqr_scale"] = scale
    out["geom_ok"] = 1.0
    out["geom_status"] = "scage_prepared"
    out["gpu"] = int(args.gpu)
    out["wall_time_s"] = time.time() - t0
    for col in desc.columns:
        out[f"valuefeat_{col}"] = desc[col].to_numpy(dtype=float)
    out.to_csv(fold_path, index=False)
    result = {
        "task": label,
        "task_type": task_type,
        "seed": int(args.seed),
        "fold": int(args.fold),
        "n": int(len(out)),
        "train_n": int(len(train_df)),
        "f0_loss_mean": float(np.mean(f0_loss)),
        "f1_loss_mean": float(np.mean(f1_loss)),
        "delta_loss_mean": float(np.mean(f0_loss - f1_loss)),
        "delta_positive_fraction": float(np.mean((f0_loss - f1_loss) > 0)),
        "geom_ok_rate": 1.0,
        "fold_path": str(fold_path),
        "elapsed_s": time.time() - t0,
        **scage_info,
        **metric_row(task_type, y_hold, f0_pred, "f0"),
        **metric_row(task_type, y_hold, scage_pred, "f1"),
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
        return {"task": task, "seed": seed, "fold": fold, "returncode": int(proc.returncode), "elapsed_s": time.time() - t0, "error": proc.stderr[-3000:]}
    job_path = Path("artifacts") / run_name / "fold_jobs" / f"{task}_seed_{seed}_fold_{fold}.json"
    row = json.loads(job_path.read_text(encoding="utf-8"))
    row["returncode"] = 0
    return row


def write_scage_report(run_name: str, summary_df: pd.DataFrame, job_df: pd.DataFrame) -> None:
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
        "# cached SCAGE OOF Geometry Value Labels",
        "",
        "## Protocol",
        "",
        "- Scope: proper-training split only; official valid/test are not used for value labels.",
        "- Fold unit: greedy Murcko-scaffold groups.",
        "- F0 expert: ECFP LightGBM.",
        "- F1 expert: official SCAGE architecture with pretrained checkpoint and single MMFF conformer features.",
        "- Value target: F0 bounded loss minus SCAGE bounded loss; positive means buying SCAGE geometry helped the held-out molecule.",
        "- Value predictor audit: cross-validated LightGBM using only F0-visible RDKit descriptors and F0 prediction.",
        "",
        "## Summary",
        "",
        summary_df[present].to_markdown(index=False) if len(summary_df) else "No completed OOF labels.",
        "",
        "## Key Findings",
        "",
        f"1. Completed fold jobs: {complete_jobs}/{total_jobs}.",
        f"2. Mean OOF SCAGE geometry value is positive on {positive_tasks}/{summary_df['task'].nunique() if len(summary_df) else 0} tasks.",
        f"3. F0-visible value features show positive Spearman above 0.1 on {predictable_tasks}/{summary_df['task'].nunique() if len(summary_df) else 0} tasks.",
        "4. These labels are the preferred cached input when they differ from the faster DistanceMPNN OOF audit.",
    ]
    Path("reports", f"{run_name}_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def manager(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    split_seed = int(cfg.get("seed", 2027))
    seeds = args.seeds or [int(s) for s in cfg.get("seeds", DEFAULT_SEEDS)]
    tasks = selected_tasks(cfg, set(args.tasks or DEFAULT_TASKS))
    gpu_ids = args.gpus
    if gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else [-1]
    if not gpu_ids:
        gpu_ids = [-1]
    max_parallel = args.max_parallel or len(gpu_ids)
    max_parallel = max(1, min(int(max_parallel), len(gpu_ids)))
    ensure_dirs(Path("artifacts") / args.run_name, Path("logs") / args.run_name, Path("data/value_labels") / args.run_name, "reports/tables")
    prepare_rows = []
    jobs = []
    for task in tasks:
        label = task_label(task)
        splits = load_scage_splits(cfg, task, args)
        frame = rows_frame(splits["train"])
        folds = make_scaffold_folds(frame, int(args.folds), split_seed + min(seeds))
        prepare_rows.append({"task": label, "n": int(len(frame)), "folds": int(len(folds)), "source_run_name": args.source_run_name})
        for seed in seeds:
            seed_folds = make_scaffold_folds(frame, int(args.folds), split_seed + int(seed))
            for fold, hold_idx in enumerate(seed_folds):
                if len(hold_idx) == 0 or len(hold_idx) >= len(frame):
                    continue
                jobs.append({"task": label, "seed": int(seed), "fold": int(fold)})
    write_json(Path("artifacts") / args.run_name / "prepare_summary.json", {"tasks": prepare_rows})
    pending = deque(jobs)
    available = deque(gpu_ids[:max_parallel])
    done_rows: list[dict[str, Any]] = []
    python_bin = sys.executable
    with ThreadPoolExecutor(max_workers=max_parallel) as ex:
        running = {}
        while pending or running:
            while pending and available:
                gpu = available.popleft()
                job = pending.popleft()
                cmd = [
                    python_bin,
                    "experiments/build_oof_geometry.py",
                    "--worker",
                    "--config",
                    args.config,
                    "--run-name",
                    args.run_name,
                    "--source-run-name",
                    args.source_run_name,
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
                    "--lr",
                    str(args.lr),
                    "--weight-decay",
                    str(args.weight_decay),
                    "--dropout",
                    str(args.dropout),
                    "--embedding-dim",
                    str(args.embedding_dim),
                    "--hidden-dim",
                    str(args.hidden_dim),
                    "--layers",
                    str(args.layers),
                    "--heads",
                    str(args.heads),
                    "--num-kernel",
                    str(args.num_kernel),
                    "--aux-weight",
                    str(args.aux_weight),
                    "--pretrained-path",
                    args.pretrained_path,
                    "--freeze-layers",
                    str(args.freeze_layers),
                    "--torch-num-threads",
                    str(args.torch_num_threads),
                    "--ecfp-radius",
                    str(args.ecfp_radius),
                    "--ecfp-bits",
                    str(args.ecfp_bits),
                    "--lgbm-n-jobs",
                    str(args.lgbm_n_jobs),
                ]
                if args.smoke_n is not None:
                    cmd.extend(["--smoke-n", str(args.smoke_n)])
                if args.force:
                    cmd.append("--force")
                env = os.environ.copy()
                env["PYTHONPATH"] = f"{SRC}:{SCAGE_ROOT}:{env.get('PYTHONPATH', '')}"
                for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
                    env[key] = "1"
                log_path = Path("logs") / args.run_name / f"{job['task']}_seed_{job['seed']}_fold_{job['fold']}.log"
                fut = ex.submit(run_subprocess, cmd, env, log_path)
                running[fut] = gpu
            done, _ = wait(running.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                gpu = running.pop(fut)
                available.append(gpu)
                done_rows.append(fut.result())
                pd.DataFrame(done_rows).to_csv(Path("reports/tables") / f"table_{args.run_name}_fold_jobs.partial.csv", index=False)
    job_df = pd.DataFrame(done_rows).sort_values(["task", "seed", "fold"]).reset_index(drop=True)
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
    write_scage_report(args.run_name, summary_df, job_df)
    write_json(
        Path("artifacts") / args.run_name / "summary.json",
        {
            "run_name": args.run_name,
            "config": args.config,
            "source_run_name": args.source_run_name,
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
                "f1": "SCAGE pretrained single-conformer",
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
