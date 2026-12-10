from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import re
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SCAGE_ROOT = ROOT / "external" / "scage"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SCAGE_ROOT))

from geoacquire.tdc_io import load_task, task_label  # noqa: E402
from geoacquire.utils import ensure_dirs, load_yaml, set_seed, write_json  # noqa: E402

from data_process.compound_tools import Compound3DKit, CompoundKit, mol_to_data_pkl  # noqa: E402
from data_process.data_collator import collator_finetune_pkl  # noqa: E402
from data_process.function_group_constant import nfg  # noqa: E402
from models.scage import Scage  # noqa: E402
from utils.global_var_util import DEFAULTS, GlobalVar  # noqa: E402
from utils.loss_util import get_balanced_atom_fg_loss  # noqa: E402
from utils.userconfig_util import config_dataset_form  # noqa: E402


TASK_ORDER = ["ESOL", "FreeSolv", "Lipophilicity", "QMugs_dipole", "TDC_AqSolDB", "TDC_BBB"]
REGRESSION = "regression"
CLASSIFICATION = "classification"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prepare", "train", "analyze", "all"], default="all")
    p.add_argument("--config", default="configs/dev6.yaml")
    p.add_argument("--run-name", default="scage_scratch")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--task", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-workers", type=int, default=96)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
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
    p.add_argument("--pretrained-path", default=None)
    p.add_argument("--freeze-layers", type=int, default=0)
    p.add_argument("--torch-num-threads", type=int, default=int(os.environ.get("TORCH_NUM_THREADS", "40")))
    p.add_argument("--baseline-summary", default="reports/tables/table_step4_chemprop_f0_dev6_summary.csv")
    p.add_argument("--baseline-name", default="Chemprop F0")
    p.add_argument("--analysis-prefix", default=None)
    p.add_argument("--suite-name", default=None)
    p.add_argument("--prepare-timeout-s", type=int, default=int(os.environ.get("SCAGE_PREPARE_TIMEOUT_S", "60")))
    p.add_argument("--prepare-chunksize", type=int, default=int(os.environ.get("SCAGE_PREPARE_CHUNKSIZE", "1")))
    p.add_argument("--mmff-num-confs", type=int, default=int(os.environ.get("SCAGE_MMFF_NUM_CONFS", "10")))
    p.add_argument("--mmff-max-iters", type=int, default=int(os.environ.get("SCAGE_MMFF_MAX_ITERS", "200")))
    p.add_argument("--smoke-n", type=int, default=None)
    p.add_argument("--force-prepare", action="store_true")
    return p.parse_args()


class ScageListDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return copy.deepcopy(self.rows[idx])


def metric_for(task_type: str) -> tuple[str, str]:
    if task_type == CLASSIFICATION:
        return "auroc", "zero_one_risk"
    return "spearman", "mae"


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_pred) == 0 or np.std(y_true) == 0:
        return float("nan")
    return float(spearmanr(y_true, y_pred).correlation)


def metric_dict(task_type: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out: dict[str, float] = {}
    if task_type == CLASSIFICATION:
        labels = y_true.astype(int)
        out["auroc"] = float(roc_auc_score(labels, y_pred)) if len(np.unique(labels)) == 2 else float("nan")
        out["auprc"] = float(average_precision_score(labels, y_pred)) if len(np.unique(labels)) == 2 else float("nan")
        out["zero_one_risk"] = float(np.mean((y_pred >= 0.5).astype(int) != labels))
    else:
        out["mae"] = float(mean_absolute_error(y_true, y_pred))
        out["rmse"] = float(math.sqrt(mean_squared_error(y_true, y_pred)))
        out["spearman"] = safe_spearman(y_true, y_pred)
    return out


def selected_tasks(cfg: dict[str, Any], names: set[str] | None) -> list[dict[str, Any]]:
    tasks = []
    for task in cfg.get("tasks", []):
        label = task_label(task)
        if names and label not in names and str(task.get("name")) not in names:
            continue
        tasks.append(dict(task))
    return tasks


def split_rows(cfg: dict[str, Any], task_spec: dict[str, Any]) -> dict[str, pd.DataFrame]:
    split = load_task(
        task_spec,
        cache=cfg.get("tdc_cache", "data/cache/tdc"),
        seed=int(cfg.get("seed", 2027)),
        external_cache=cfg.get("external_cache", "data/cache/external"),
    )
    out = {}
    for name, df in split.items():
        d = df[["smiles", "y"]].copy().reset_index(drop=True)
        d["split"] = name
        d["row_id"] = np.arange(len(d), dtype=int)
        out[name] = d
    return out


def process_one(row: dict[str, Any]) -> dict[str, Any] | None:
    smi = str(row["smiles"])
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    timeout_s = int(os.environ.get("SCAGE_PREPARE_TIMEOUT_S", "60"))
    old_handler = None
    try:
        if timeout_s > 0 and hasattr(signal, "SIGALRM"):
            old_handler = signal.signal(signal.SIGALRM, handle_prepare_timeout)
            signal.alarm(timeout_s)
        data = mol_to_data_pkl(mol)
    except Exception:
        return None
    finally:
        if old_handler is not None:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    if data is None:
        return None
    data["smiles"] = smi
    data["label"] = np.array([float(row["y"])], dtype=np.float32)
    data["_row_id"] = int(row["row_id"])
    data["_split"] = str(row["split"])
    return data


def handle_prepare_timeout(signum: int, frame: Any) -> None:
    raise TimeoutError("SCAGE per-molecule feature extraction timed out")


def configure_mmff(num_confs: int, max_iters: int) -> None:
    num_confs = max(1, int(num_confs))
    max_iters = max(1, int(max_iters))
    if num_confs == 10 and max_iters == 200:
        return

    def fast_mmff_atom_poses(mol: Chem.Mol, numConfs: int | None = None, return_energy: bool = False):
        try:
            new_mol = Chem.AddHs(mol)
            conf_count = num_confs
            conf_ids = list(AllChem.EmbedMultipleConfs(new_mol, numConfs=conf_count, randomSeed=42, numThreads=1))
            res = AllChem.MMFFOptimizeMoleculeConfs(new_mol, maxIters=max_iters, numThreads=1)
            if not conf_ids or not res:
                raise RuntimeError("No MMFF conformer generated")
            best = int(np.argmin([x[1] for x in res]))
            best_conf_id = int(conf_ids[best]) if best < len(conf_ids) else best
            energy = float(res[best][1])
            new_mol = Chem.RemoveHs(new_mol)
            conf = new_mol.GetConformer(id=best_conf_id)
        except Exception:
            new_mol = mol
            AllChem.Compute2DCoords(new_mol)
            energy = 0.0
            conf = new_mol.GetConformer()
        atom_poses = Compound3DKit.get_atom_poses(new_mol, conf)
        if return_energy:
            return new_mol, atom_poses, energy
        return new_mol, atom_poses

    Compound3DKit.get_MMFF_atom_poses = staticmethod(fast_mmff_atom_poses)


def scage_feature_name(args: argparse.Namespace) -> str:
    suffix = "pretrained" if args.pretrained_path else "scratch"
    confs = int(args.mmff_num_confs)
    max_iters = int(args.mmff_max_iters)
    if confs == 10 and max_iters == 200:
        return f"SCAGE_MMFF10_{suffix}"
    return f"SCAGE_MMFF{confs}i{max_iters}_{suffix}"


def prepare_task(cfg: dict[str, Any], task_spec: dict[str, Any], run_name: str, max_workers: int, force: bool) -> dict[str, Any]:
    label = task_label(task_spec)
    out_dir = Path("artifacts") / run_name / "data"
    ensure_dirs(out_dir)
    out_path = out_dir / f"{label}.pkl"
    meta_path = out_dir / f"{label}_meta.json"
    if out_path.exists() and meta_path.exists() and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    split = split_rows(cfg, task_spec)
    full = pd.concat(split.values(), ignore_index=True)
    rows = full.to_dict(orient="records")
    t0 = time.time()
    if max_workers <= 1:
        processed = [process_one(r) for r in rows]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            chunksize = max(1, int(os.environ.get("SCAGE_PREPARE_CHUNKSIZE", "1")))
            processed = list(ex.map(process_one, rows, chunksize=chunksize))
    kept = [r for r in processed if r is not None]
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    for item in kept:
        by_split[str(item.pop("_split"))].append(item)
    for key in by_split:
        by_split[key] = sorted(by_split[key], key=lambda r: int(r.pop("_row_id")))
    with out_path.open("wb") as f:
        pickle.dump(by_split, f)
    raw_counts = {k: int(len(v)) for k, v in split.items()}
    kept_counts = {k: int(len(by_split[k])) for k in by_split}
    meta = {
        "task": label,
        "task_type": str(task_spec["type"]),
        "path": str(out_path),
        "raw_counts": raw_counts,
        "kept_counts": kept_counts,
        "filtered_counts": {k: raw_counts[k] - kept_counts[k] for k in raw_counts},
        "mmff_num_confs": int(os.environ.get("SCAGE_MMFF_NUM_CONFS", "10")),
        "mmff_max_iters": int(os.environ.get("SCAGE_MMFF_MAX_ITERS", "200")),
        "prepare_timeout_s": int(os.environ.get("SCAGE_PREPARE_TIMEOUT_S", "60")),
        "prepare_chunksize": int(os.environ.get("SCAGE_PREPARE_CHUNKSIZE", "1")),
        "elapsed_s": time.time() - t0,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def prepare_all(args: argparse.Namespace, cfg: dict[str, Any], task_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ensure_dirs("artifacts", "reports/tables")
    os.environ["SCAGE_PREPARE_TIMEOUT_S"] = str(max(0, int(args.prepare_timeout_s)))
    os.environ["SCAGE_PREPARE_CHUNKSIZE"] = str(max(1, int(args.prepare_chunksize)))
    os.environ["SCAGE_MMFF_NUM_CONFS"] = str(max(1, int(args.mmff_num_confs)))
    os.environ["SCAGE_MMFF_MAX_ITERS"] = str(max(1, int(args.mmff_max_iters)))
    configure_mmff(int(args.mmff_num_confs), int(args.mmff_max_iters))
    metas = []
    for spec in task_specs:
        meta = prepare_task(cfg, spec, args.run_name, args.max_workers, args.force_prepare)
        print(json.dumps(meta, sort_keys=True))
        metas.append(meta)
    write_json(f"artifacts/{args.run_name}_prepare_summary.json", {"tasks": metas})
    return metas


def configure_scage(args: argparse.Namespace) -> None:
    config_dataset_form("pkl", {})
    DEFAULTS.DROP_RATE = args.dropout
    GlobalVar.dist_bar = [20, 100]
    GlobalVar.embedding_style = "more"
    GlobalVar.transformer_dim = args.embedding_dim
    GlobalVar.ffn_dim = args.hidden_dim
    GlobalVar.num_heads = args.heads
    GlobalVar.freeze_layers = 0
    GlobalVar.use_ckpt = False
    GlobalVar.parallel_train = False
    GlobalVar.pretrain_task = ["finger", "fg"]
    GlobalVar.finetune_task = ["finger", "fg"]
    GlobalVar.is_mol_net_tasks = False


def make_model(args: argparse.Namespace, num_tasks: int = 1) -> Scage:
    configure_scage(args)
    return Scage(
        mode="finetune",
        atom_names=CompoundKit.atom_vocab_dict.keys(),
        atom_embed_dim=args.embedding_dim,
        num_kernel=args.num_kernel,
        layer_num=args.layers,
        num_heads=args.heads,
        atom_FG_class=nfg() + 1,
        hidden_size=args.hidden_dim,
        num_tasks=num_tasks,
    )


def load_pretrained_weights(model: torch.nn.Module, pretrained_path: str | None) -> dict[str, Any]:
    if not pretrained_path:
        return {"pretrained_path": None, "pretrained_total_keys": 0, "pretrained_loaded_keys": 0}
    path = Path(pretrained_path)
    if not path.exists():
        raise FileNotFoundError(f"SCAGE pretrained checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict):
        raise RuntimeError(f"Unsupported checkpoint payload in {path}: {type(state)!r}")
    current = model.state_dict()
    loaded = {}
    skipped_shape = []
    skipped_missing = []
    for key, value in state.items():
        norm_key = key[7:] if str(key).startswith("module.") else str(key)
        if norm_key not in current:
            skipped_missing.append(norm_key)
            continue
        if tuple(value.shape) != tuple(current[norm_key].shape):
            skipped_shape.append(norm_key)
            continue
        loaded[norm_key] = value
    current.update(loaded)
    model.load_state_dict(current, strict=True)
    return {
        "pretrained_path": str(path),
        "pretrained_total_keys": int(len(state)),
        "pretrained_loaded_keys": int(len(loaded)),
        "pretrained_skipped_missing": int(len(skipped_missing)),
        "pretrained_skipped_shape": int(len(skipped_shape)),
    }


def freeze_encoder_layers(model: torch.nn.Module, layers: int) -> list[str]:
    if layers <= 0:
        return []
    frozen = []
    prefixes = [f"EncoderAtomList.{i}." for i in range(layers)]
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in prefixes):
            param.requires_grad = False
            frozen.append(name)
    return frozen


def acquire_job_lock(result_path: Path) -> tuple[int | None, Path]:
    lock_path = result_path.with_suffix(result_path.suffix + ".lock")
    if result_path.exists():
        print(json.dumps({"skipped": True, "reason": "result_exists", "result": str(result_path)}))
        return None, lock_path
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "time": time.time()}).encode("utf-8"))
            return fd, lock_path
        except FileExistsError:
            try:
                payload = json.loads(lock_path.read_text(encoding="utf-8"))
                pid = int(payload.get("pid", -1))
                os.kill(pid, 0)
                print(json.dumps({"skipped": True, "reason": "lock_exists", "pid": pid, "result": str(result_path)}))
                return None, lock_path
            except ProcessLookupError:
                lock_path.unlink(missing_ok=True)
            except Exception:
                if time.time() - lock_path.stat().st_mtime > 12 * 3600:
                    lock_path.unlink(missing_ok=True)
                else:
                    print(json.dumps({"skipped": True, "reason": "lock_exists", "result": str(result_path)}))
                    return None, lock_path


def release_job_lock(fd: int | None, lock_path: Path) -> None:
    if fd is not None:
        os.close(fd)
    lock_path.unlink(missing_ok=True)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for key, val in batch.items():
        if val is None or isinstance(val, list):
            continue
        out[key] = val.to(device) if hasattr(val, "to") else val
    out["edge_weight"] = None
    return out


def compute_loss(
    pred: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    task_type: str,
    aux_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    graph_pred = pred["graph_feature"].view(-1)
    label = batch["label"].float().view(-1)
    if task_type == CLASSIFICATION:
        main_loss = F.binary_cross_entropy_with_logits(graph_pred, label)
        out_pred = torch.sigmoid(graph_pred)
    else:
        main_loss = F.mse_loss(graph_pred, label)
        out_pred = graph_pred
    finger_loss = F.binary_cross_entropy_with_logits(pred["finger_feature"], batch["morgan2048_fp"].float())
    try:
        atom_fg_loss = get_balanced_atom_fg_loss(
            pred["atom_fg"],
            batch["function_group_index"],
            loss_f_atom_fg=F.binary_cross_entropy_with_logits,
            advanced=False,
        )
        if not torch.isfinite(atom_fg_loss):
            atom_fg_loss = torch.zeros((), device=graph_pred.device)
    except Exception:
        atom_fg_loss = torch.zeros((), device=graph_pred.device)
    loss = main_loss + aux_weight * (finger_loss + atom_fg_loss)
    return loss, out_pred.detach()


def loader(rows: list[dict[str, Any]], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        ScageListDataset(rows),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
        collate_fn=collator_finetune_pkl,
        drop_last=False,
    )


def predict(
    model: torch.nn.Module,
    rows: list[dict[str, Any]],
    task_type: str,
    device: torch.device,
    batch_size: int,
    y_mean: float,
    y_std: float,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    y_true: list[float] = []
    y_pred: list[float] = []
    smiles: list[str] = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            batch_smiles = [str(r["smiles"]) for r in batch_rows]
            raw_batch = collator_finetune_pkl([copy.deepcopy(r) for r in batch_rows])
            batch = move_batch(raw_batch, device)
            pred = model(batch)["graph_feature"].view(-1)
            if task_type == CLASSIFICATION:
                pred_np = torch.sigmoid(pred).detach().cpu().numpy()
            else:
                pred_np = pred.detach().cpu().numpy() * y_std + y_mean
            label_np = raw_batch["label"].view(-1).detach().cpu().numpy()
            if task_type == REGRESSION:
                label_np = label_np * y_std + y_mean
            y_true.extend([float(x) for x in label_np])
            y_pred.extend([float(x) for x in pred_np])
            smiles.extend([str(x) for x in batch_smiles])
    return np.asarray(y_true), np.asarray(y_pred), smiles


def normalize_regression_labels(rows: list[dict[str, Any]], y_mean: float, y_std: float) -> list[dict[str, Any]]:
    out = []
    for item in rows:
        r = copy.deepcopy(item)
        r["label"] = np.array([(float(np.asarray(r["label"]).reshape(-1)[0]) - y_mean) / y_std], dtype=np.float32)
        out.append(r)
    return out


def train_one(args: argparse.Namespace, cfg: dict[str, Any], task_spec: dict[str, Any], seed: int) -> dict[str, Any]:
    label = task_label(task_spec)
    task_type = str(task_spec["type"])
    result_path = Path("artifacts") / args.run_name / f"{label}_seed_{seed}.json"
    lock_fd, lock_path = acquire_job_lock(result_path)
    if lock_fd is None:
        return {"skipped": True, "task": label, "seed": seed, "result": str(result_path)}
    if args.torch_num_threads > 0:
        torch.set_num_threads(int(args.torch_num_threads))
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and args.gpu >= 0:
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")
    data_path = Path("artifacts") / args.run_name / "data" / f"{label}.pkl"
    if not data_path.exists():
        prepare_task(cfg, task_spec, args.run_name, args.max_workers, force=False)
    with data_path.open("rb") as f:
        splits: dict[str, list[dict[str, Any]]] = pickle.load(f)
    if args.smoke_n is not None:
        splits = {k: v[: args.smoke_n] for k, v in splits.items()}
    y_mean = 0.0
    y_std = 1.0
    if task_type == REGRESSION:
        train_y = np.array([float(np.asarray(r["label"]).reshape(-1)[0]) for r in splits["train"]], dtype=float)
        y_mean = float(train_y.mean())
        y_std = float(train_y.std())
        if y_std < 1e-8:
            y_std = 1.0
        splits = {k: normalize_regression_labels(v, y_mean, y_std) for k, v in splits.items()}
    model = make_model(args)
    pretrain_info = load_pretrained_weights(model, args.pretrained_path)
    frozen_params = freeze_encoder_layers(model, args.freeze_layers)
    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    mode = "max"
    best_valid = -float("inf")
    bad_epochs = 0
    best_state = copy.deepcopy(model.state_dict())
    history = []
    t0 = time.time()
    train_loader = loader(splits["train"], args.batch_size, shuffle=True)
    primary, _ = metric_for(task_type)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for raw_batch in train_loader:
            batch = move_batch(raw_batch, device)
            opt.zero_grad(set_to_none=True)
            pred = model(batch)
            loss, _ = compute_loss(pred, batch, task_type, args.aux_weight)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                losses.append(float(loss.detach().cpu()))
        yv, pv, _ = predict(model, splits["valid"], task_type, device, args.batch_size, y_mean, y_std)
        valid_metrics = metric_dict(task_type, yv, pv)
        score = valid_metrics[primary]
        improved = bool(np.isfinite(score) and score > best_valid)
        if improved:
            best_valid = float(score)
            bad_epochs = 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad_epochs += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                f"valid_{primary}": float(score) if np.isfinite(score) else float("nan"),
                "best_valid": best_valid,
            }
        )
        if bad_epochs >= args.patience:
            break
    model.load_state_dict(best_state)
    model.to(device)
    yt, pt, smiles = predict(model, splits["test"], task_type, device, args.batch_size, y_mean, y_std)
    test_metrics = metric_dict(task_type, yt, pt)
    out_dir = Path("artifacts") / args.run_name / "predictions"
    ckpt_dir = Path("checkpoints") / args.run_name
    ensure_dirs(out_dir, ckpt_dir)
    pred_path = out_dir / f"{label}_seed_{seed}_test.csv"
    pd.DataFrame({"smiles": smiles, "y_true": yt, "y_pred": pt}).to_csv(pred_path, index=False)
    ckpt_path = ckpt_dir / f"{label}_seed_{seed}.pt"
    torch.save(
        {
            "model_state": best_state,
            "task": label,
            "seed": seed,
            "args": vars(args),
            "y_mean": y_mean,
            "y_std": y_std,
            "best_valid": best_valid,
            "history": history,
        },
        ckpt_path,
    )
    model_name = "SCAGE_pretrained" if args.pretrained_path else "SCAGE_scratch"
    feature_name = scage_feature_name(args)
    result = {
        "task": label,
        "task_type": task_type,
        "feature": feature_name,
        "model": model_name,
        "mmff_num_confs": int(args.mmff_num_confs),
        "mmff_max_iters": int(args.mmff_max_iters),
        "seed": seed,
        "epochs_ran": int(history[-1]["epoch"]) if history else 0,
        "best_valid_primary": best_valid,
        "elapsed_s": time.time() - t0,
        "gpu": int(args.gpu),
        "train_n": int(len(splits["train"])),
        "valid_n": int(len(splits["valid"])),
        "test_n": int(len(splits["test"])),
        "pred_path": str(pred_path),
        "checkpoint": str(ckpt_path),
        "freeze_layers": int(args.freeze_layers),
        "frozen_param_count": int(len(frozen_params)),
        **pretrain_info,
        **test_metrics,
    }
    write_json(result_path, result)
    release_job_lock(lock_fd, lock_path)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["mae", "rmse", "spearman", "auroc", "auprc", "zero_one_risk"]
    present = [c for c in metric_cols if c in df.columns]
    agg = (
        df.groupby(["task", "task_type", "feature", "model"], dropna=False)[present]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg.columns = [
        "_".join([str(x) for x in col if str(x)])
        if isinstance(col, tuple)
        else str(col)
        for col in agg.columns
    ]
    return agg.sort_values(["task", "model"]).reset_index(drop=True)


def slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text.strip()).strip("_").lower()
    return slug or "baseline"


def analysis_stems(args: argparse.Namespace) -> tuple[str, str, str]:
    if not args.analysis_prefix and not args.suite_name:
        table_stem = f"table_step5_{args.run_name}_dev6"
        return table_stem, f"{table_stem}_summary", f"run_{args.run_name}_analysis"
    prefix = args.analysis_prefix or "run_"
    suite = args.suite_name or "dev6"
    run_tag = args.run_name if str(args.run_name).endswith(suite) else f"{args.run_name}_{suite}"
    table_stem = f"table_{prefix}_{run_tag}"
    return table_stem, f"{table_stem}_summary", f"{prefix}_{args.run_name}_analysis"


def analyze(args: argparse.Namespace, task_specs: list[dict[str, Any]]) -> dict[str, Any]:
    ensure_dirs("reports/tables", "artifacts")
    rows = []
    for spec in task_specs:
        label = task_label(spec)
        for path in sorted((Path("artifacts") / args.run_name).glob(f"{label}_seed_*.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    df = pd.DataFrame(rows)
    table_stem, summary_stem, report_stem = analysis_stems(args)
    if len(df):
        df.to_csv(Path("reports/tables") / f"{table_stem}.csv", index=False)
        (Path("reports/tables") / f"{table_stem}.md").write_text(df.to_markdown(index=False), encoding="utf-8")
        summ = summarize(df)
    else:
        summ = pd.DataFrame()
    summ.to_csv(Path("reports/tables") / f"{summary_stem}.csv", index=False)
    (Path("reports/tables") / f"{summary_stem}.md").write_text(summ.to_markdown(index=False), encoding="utf-8")
    baseline_path = Path(args.baseline_summary)
    baseline = pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()
    baseline_name = str(args.baseline_name)
    baseline_slug = slugify(baseline_name)
    comparisons = []
    for _, row in summ.iterrows():
        task = str(row["task"])
        task_type = str(row["task_type"])
        primary, secondary = metric_for(task_type)
        primary_value = float(row[f"{primary}_mean"])
        comp = {
            "task": task,
            "task_type": task_type,
            "model": str(row["model"]),
            "primary_metric": primary,
            "scage_primary": primary_value,
            "secondary_metric": secondary,
            "scage_secondary": float(row[f"{secondary}_mean"]),
            "baseline_name": baseline_name,
            "baseline_available": False,
        }
        if len(baseline) and "task" in baseline:
            base_rows = baseline[baseline["task"].astype(str) == task]
            primary_col = f"{primary}_mean"
            secondary_col = f"{secondary}_mean"
            if len(base_rows) and primary_col in base_rows and secondary_col in base_rows:
                base = base_rows.iloc[0]
                base_primary = float(base[primary_col])
                comp.update(
                    {
                        "baseline_available": True,
                        "baseline_primary": base_primary,
                        "delta_vs_baseline": primary_value - base_primary,
                        "baseline_secondary": float(base[secondary_col]),
                    }
                )
        comparisons.append(comp)
    comp_df = pd.DataFrame(comparisons)
    comp_stem = f"{table_stem}_vs_{baseline_slug}"
    comp_df.to_csv(Path("reports/tables") / f"{comp_stem}.csv", index=False)
    (Path("reports/tables") / f"{comp_stem}.md").write_text(comp_df.to_markdown(index=False), encoding="utf-8")
    comparable = comp_df[comp_df.get("baseline_available", False) == True] if len(comp_df) else pd.DataFrame()
    wins = int((comparable["delta_vs_baseline"] > 0).sum()) if len(comparable) else 0
    report_path = Path("reports") / f"{report_stem}.md"
    completed = int(summ["task"].nunique()) if len(summ) else 0
    comparable_tasks = int(comparable["task"].nunique()) if len(comparable) else 0
    models = ", ".join(sorted(df["model"].dropna().unique())) if len(df) and "model" in df else "SCAGE"
    uses_pretrain = bool(len(df) and "pretrained_path" in df and df["pretrained_path"].notna().any())
    lines = [
        "# cached SCAGE Baseline",
        "",
        "## Run",
        "",
        "- Source: official `KazeDog/scage` release commit `578236f0995190095a681aba19498b392c42f8cf`, obtained from its upstream repository.",
        "- Environment: the documented geometry-expert dependencies.",
        "- Protocol: GeoAcquire fixed train/valid/test splits; validation-only early stopping; test evaluated once after checkpoint selection.",
        f"- Model: {models}.",
        (
            "- Pretraining: official `weights/pretrain/pretrain.pth` was loaded by matching checkpoint keys into the finetune model."
            if uses_pretrain
            else "- Important limitation: official SCAGE pretraining weights were not used in this run. This is a SCAGE architecture/feature baseline from scratch, not the published pretrained SCAGE result."
        ),
        "- Regression labels are train-standardized for optimization and inverted for metrics.",
        "",
        "## Raw Summary",
        "",
        summ.to_markdown(index=False) if len(summ) else "No completed jobs.",
        "",
        f"## Comparison vs {baseline_name}",
        "",
        comp_df.to_markdown(index=False) if len(comp_df) else "No completed jobs.",
        "",
        "## Key Findings",
        "",
        f"1. Completed SCAGE tasks: {completed}/{len(task_specs)}.",
        f"2. SCAGE improves over {baseline_name} on {wins}/{comparable_tasks} comparable tasks by primary metric.",
        (
            "3. This run uses the available official SCAGE pretraining checkpoint, but it is still evaluated under GeoAcquire fixed splits rather than the original paper protocol."
            if uses_pretrain
            else "3. Because this run excludes official pretraining, weak results should not be interpreted as failure of the published SCAGE idea."
        ),
        "4. Results should be used as a static baseline comparison, not as GeoAcquire's main adaptive acquisition claim.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        "run_name": args.run_name,
        "completed_tasks": completed,
        "baseline_name": baseline_name,
        "comparable_tasks": comparable_tasks,
        "wins_vs_baseline": wins,
        "uses_pretrain": uses_pretrain,
        "report": str(report_path),
        "tables": [
            f"reports/tables/{table_stem}.csv",
            f"reports/tables/{summary_stem}.csv",
            f"reports/tables/{comp_stem}.csv",
        ],
    }
    if baseline_slug.startswith("chemprop"):
        payload["wins_vs_chemprop"] = wins
    write_json(f"artifacts/{args.run_name}_analysis_summary.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    seed_list = args.seeds or [int(s) for s in cfg.get("seeds", [int(cfg.get("seed", 2027))])]
    task_names = set(args.tasks or [])
    if args.task:
        task_names.add(args.task)
    task_specs = selected_tasks(cfg, task_names if task_names else None)
    if not task_specs:
        raise RuntimeError("No tasks selected")
    if args.mode in {"prepare", "all"}:
        prepare_all(args, cfg, task_specs)
    if args.mode in {"train", "all"}:
        if len(task_specs) != 1 and args.mode == "train":
            raise RuntimeError("--mode train expects exactly one --task")
        for spec in task_specs:
            for seed in ([args.seed] if args.seed is not None else seed_list):
                train_one(args, cfg, spec, int(seed))
    if args.mode in {"analyze", "all"}:
        analyze(args, selected_tasks(cfg, set(args.tasks or TASK_ORDER)))


if __name__ == "__main__":
    main()
