from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from geoacquire.chem import mol_from_smiles, morgan_features, stable_int
from geoacquire.metrics import classification_metrics, regression_metrics
from geoacquire.tdc_io import load_task, task_label
from geoacquire.utils import available_workers, ensure_dirs, load_yaml, set_seed, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dev6.yaml")
    p.add_argument("--tier", default="F1", choices=["F1"])
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--gpus", nargs="*", type=int, default=None)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--use-ecfp", action="store_true")
    p.add_argument("--ecfp-radius", type=int, default=2)
    p.add_argument("--ecfp-bits", type=int, default=2048)
    p.add_argument("--rbf", type=int, default=32)
    p.add_argument("--cutoff", type=float, default=6.0)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--run-name", default="learned3d_f1")
    p.add_argument("--timeout-s", type=int, default=60)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--task", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def tier_conformer_config(tier: str, cfg: dict[str, Any]) -> dict[str, Any]:
    base = dict(cfg.get("conformer", {}))
    if tier == "F1":
        base.update({"initial_confs": 1, "keep_confs": 1, "max_mmff_iters": 300})
    else:
        raise ValueError(f"Unsupported learned3d tier {tier}")
    return base


def select_rows(df: pd.DataFrame, seed: int, sample_n: int | None, is_test: bool = False) -> pd.DataFrame:
    clean = df.dropna(subset=["smiles", "y"]).copy()
    if sample_n and not is_test and len(clean) > sample_n:
        clean = clean.sample(sample_n, random_state=seed)
    if sample_n and is_test and len(clean) > max(500, sample_n // 3):
        clean = clean.sample(max(500, sample_n // 3), random_state=seed)
    return clean.reset_index(drop=True)


def fallback_from_smiles(smiles: str, status: str, error: str | None = None) -> dict[str, Any]:
    mol = mol_from_smiles(smiles)
    z = [int(atom.GetAtomicNum()) for atom in mol.GetAtoms()] if mol is not None else [0]
    if not z:
        z = [0]
    return {
        "smiles": smiles,
        "canonical_smiles": None,
        "inchikey": None,
        "status": status,
        "geom_ok": 0,
        "z": z,
        "coords": [[0.0, 0.0, 0.0] for _ in z],
        "n_atoms": len(z),
        "wall_time_s": 0.0,
        "error": error,
    }


def run_graph_worker(smiles: str, seed: int, conf_cfg: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    payload = json.dumps({"smiles": smiles, "seed": seed, "conf_cfg": conf_cfg})
    env = os.environ.copy()
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RDKIT_NUM_THREADS"]:
        env[key] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "experiments/graph3d_worker.py"],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
        if proc.returncode != 0:
            return fallback_from_smiles(smiles, "worker_failed", proc.stderr[-1000:])
        return json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        return fallback_from_smiles(smiles, "timeout", f"per_molecule_timeout_s={timeout_s}")


def build_graph_cache(smiles: list[str], task: str, tier: str, cfg: dict[str, Any], seed: int, timeout_s: int) -> dict[str, dict[str, Any]]:
    cache_dir = Path("data/processed/learned3d_graphs") / tier
    ensure_dirs(cache_dir)
    cache_path = cache_dir / f"{task}.pt"
    graphs: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            graphs = torch.load(cache_path, map_location="cpu")
        except Exception:
            graphs = {}
    missing = [s for s in smiles if s not in graphs]
    if not missing:
        return {s: graphs[s] for s in smiles}
    conf_cfg = tier_conformer_config(tier, cfg)
    workers = min(available_workers(cfg.get("max_workers"), int(cfg.get("reserve_cpu", 30))), 96)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(run_graph_worker, smi, stable_int(f"{seed}:{tier}:learned3d:{task}:{smi}"), conf_cfg, timeout_s): smi
            for smi in missing
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"graph_{tier}_{task}"):
            smi = futs[fut]
            graphs[smi] = fut.result()
    torch.save(graphs, cache_path)
    return {s: graphs[s] for s in smiles}


class GraphExamples(Dataset):
    def __init__(
        self,
        rows: pd.DataFrame,
        graphs: dict[str, dict[str, Any]],
        task_type: str,
        ecfp_radius: int = 2,
        ecfp_bits: int = 0,
    ):
        self.items: list[dict[str, Any]] = []
        for _, row in rows.iterrows():
            smi = str(row["smiles"])
            graph = graphs.get(smi) or fallback_from_smiles(smi, "missing_graph")
            z = torch.tensor(graph.get("z") or [0], dtype=torch.long)
            coords = torch.tensor(graph.get("coords") or [[0.0, 0.0, 0.0]], dtype=torch.float32)
            if coords.ndim != 2 or coords.shape[0] != z.numel() or coords.shape[1] != 3:
                coords = torch.zeros((z.numel(), 3), dtype=torch.float32)
            if ecfp_bits > 0:
                fp = morgan_features([smi], radius=ecfp_radius, n_bits=ecfp_bits)[0].astype(np.float32)
            else:
                fp = np.zeros((0,), dtype=np.float32)
            self.items.append(
                {
                    "smiles": smi,
                    "z": z,
                    "coords": coords,
                    "geom_ok": float(graph.get("geom_ok", 0)),
                    "ecfp": torch.tensor(fp, dtype=torch.float32),
                    "status": graph.get("status", "unknown"),
                    "y": float(row["y"]),
                    "task_type": task_type,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def collate_graphs(batch: list[dict[str, Any]], cutoff: float) -> dict[str, Any]:
    zs, coords_list, batch_idx = [], [], []
    ys, geom_ok, ecfps, smiles, statuses = [], [], [], [], []
    edge_src, edge_dst, edge_dist = [], [], []
    offset = 0
    for graph_idx, item in enumerate(batch):
        z = item["z"]
        coords = item["coords"]
        n = int(z.numel())
        zs.append(z)
        coords_list.append(coords)
        batch_idx.append(torch.full((n,), graph_idx, dtype=torch.long))
        ys.append(float(item["y"]))
        geom_ok.append(float(item["geom_ok"]))
        ecfps.append(item["ecfp"])
        smiles.append(item["smiles"])
        statuses.append(item["status"])
        if n > 1:
            dist = torch.cdist(coords, coords)
            mask = (dist <= cutoff) & (dist > 1.0e-6)
            src, dst = torch.nonzero(mask, as_tuple=True)
            edge_src.append(src + offset)
            edge_dst.append(dst + offset)
            edge_dist.append(dist[src, dst])
        offset += n
    edge_index = torch.empty((2, 0), dtype=torch.long)
    dist_tensor = torch.empty((0,), dtype=torch.float32)
    if edge_src:
        edge_index = torch.stack([torch.cat(edge_src), torch.cat(edge_dst)], dim=0)
        dist_tensor = torch.cat(edge_dist).float()
    return {
        "z": torch.cat(zs),
        "coords": torch.cat(coords_list, dim=0),
        "batch": torch.cat(batch_idx),
        "edge_index": edge_index,
        "edge_dist": dist_tensor,
        "y": torch.tensor(ys, dtype=torch.float32),
        "geom_ok": torch.tensor(geom_ok, dtype=torch.float32),
        "ecfp": torch.stack(ecfps) if ecfps and ecfps[0].numel() else torch.zeros((len(batch), 0), dtype=torch.float32),
        "n_graphs": torch.tensor(len(batch), dtype=torch.long),
        "smiles": smiles,
        "status": statuses,
    }


class DistanceMPNN(nn.Module):
    def __init__(self, hidden: int, layers: int, n_rbf: int, cutoff: float, max_z: int = 118, ecfp_bits: int = 0):
        super().__init__()
        self.cutoff = float(cutoff)
        self.max_z = int(max_z)
        self.ecfp_bits = int(ecfp_bits)
        self.atom_emb = nn.Embedding(max_z + 1, hidden, padding_idx=0)
        centers = torch.linspace(0.0, cutoff, n_rbf)
        self.register_buffer("centers", centers)
        self.gamma = 10.0 / max(cutoff, 1.0)
        self.edge_mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.Sigmoid()) for _ in range(layers)]
        )
        self.update_mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)]
        )
        self.ecfp_proj = (
            nn.Sequential(nn.Linear(self.ecfp_bits, hidden), nn.LayerNorm(hidden), nn.SiLU())
            if self.ecfp_bits > 0
            else None
        )
        head_in = hidden + 1 + (hidden if self.ecfp_bits > 0 else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = batch["z"].clamp(0, self.max_z)
        h = self.atom_emb(z)
        edge_index = batch["edge_index"]
        edge_dist = batch["edge_dist"]
        for edge_mlp, update_mlp in zip(self.edge_mlps, self.update_mlps):
            agg = torch.zeros_like(h)
            if edge_index.numel() > 0:
                src, dst = edge_index[0], edge_index[1]
                rbf = torch.exp(-self.gamma * (edge_dist[:, None] - self.centers[None, :]) ** 2)
                filt = edge_mlp(rbf)
                msg = h[src] * filt
                agg.index_add_(0, dst, msg)
            h = h + update_mlp(torch.cat([h, agg], dim=-1))
        n_graphs = int(batch["n_graphs"].item())
        pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device, dtype=h.dtype)
        pooled.index_add_(0, batch["batch"], h)
        counts = torch.bincount(batch["batch"], minlength=n_graphs).clamp_min(1).to(h.device).float().unsqueeze(-1)
        pooled = pooled / counts
        parts = [pooled, batch["geom_ok"].to(h.device).unsqueeze(-1)]
        if self.ecfp_proj is not None:
            parts.append(self.ecfp_proj(batch["ecfp"].to(h.device).float()))
        pooled = torch.cat(parts, dim=-1)
        return self.head(pooled).squeeze(-1)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def evaluate(model: nn.Module, loader: DataLoader, task_type: str, device: torch.device, y_mean: float, y_std: float) -> dict[str, float]:
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            out = model(batch)
            if task_type == "classification":
                pred = torch.sigmoid(out).detach().cpu().numpy()
            else:
                pred = (out.detach().cpu().numpy() * y_std) + y_mean
            preds.extend(pred.tolist())
            ys.extend(batch["y"].detach().cpu().numpy().tolist())
    if task_type == "classification":
        return classification_metrics(np.asarray(ys, dtype=int), np.asarray(preds, dtype=float))
    return regression_metrics(np.asarray(ys, dtype=float), np.asarray(preds, dtype=float))


def train_one(job: dict[str, Any], args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    seed = int(job["seed"])
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    task_cfg = job["task_cfg"]
    label = task_label(task_cfg)
    task_type = task_cfg.get("type", "regression")
    device = torch.device(f"cuda:{int(job['gpu'])}" if torch.cuda.is_available() and int(job["gpu"]) >= 0 else "cpu")
    split_seed = int(cfg.get("seed", 2027))
    split = load_task(
        task_cfg,
        cache=cfg.get("tdc_cache", "data/cache/tdc"),
        external_cache=cfg.get("external_cache", "data/cache/external"),
        seed=split_seed,
    )
    train_df = select_rows(split["train"], split_seed, cfg.get("sample_n"), is_test=False)
    test_df = select_rows(split["test"], split_seed, cfg.get("sample_n"), is_test=True)
    smiles = pd.concat([train_df["smiles"], test_df["smiles"]]).drop_duplicates().astype(str).tolist()
    cache_path = Path("data/processed/learned3d_graphs") / args.tier / f"{label}.pt"
    graphs = torch.load(cache_path, map_location="cpu") if cache_path.exists() else build_graph_cache(smiles, label, args.tier, cfg, split_seed, args.timeout_s)
    ecfp_bits = int(args.ecfp_bits) if args.use_ecfp else 0
    train_examples = GraphExamples(train_df, graphs, task_type, args.ecfp_radius, ecfp_bits)
    test_examples = GraphExamples(test_df, graphs, task_type, args.ecfp_radius, ecfp_bits)
    indices = np.arange(len(train_examples))
    y_train_all = np.asarray([train_examples[i]["y"] for i in range(len(train_examples))])
    stratify = y_train_all.astype(int) if task_type == "classification" and len(set(y_train_all.astype(int))) > 1 else None
    tr_idx, val_idx = train_test_split(indices, test_size=0.15, random_state=seed, stratify=stratify)
    tr_subset = torch.utils.data.Subset(train_examples, tr_idx.tolist())
    val_subset = torch.utils.data.Subset(train_examples, val_idx.tolist())
    y_tr = y_train_all[tr_idx]
    y_mean = float(np.mean(y_tr)) if task_type != "classification" else 0.0
    y_std = float(np.std(y_tr) + 1e-6) if task_type != "classification" else 1.0
    collate = lambda b: collate_graphs(b, cutoff=args.cutoff)
    train_loader = DataLoader(tr_subset, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    test_loader = DataLoader(test_examples, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    model = DistanceMPNN(args.hidden, args.layers, args.rbf, args.cutoff, ecfp_bits=ecfp_bits).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss() if task_type == "classification" else nn.MSELoss()
    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf if task_type == "classification" else np.inf
    best_epoch = 0
    stale = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            if task_type == "classification":
                target = batch["y"].float()
            else:
                target = (batch["y"].float() - y_mean) / y_std
            loss = loss_fn(out, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        val_metrics = evaluate(model, val_loader, task_type, device, y_mean, y_std)
        score = val_metrics.get("auroc", -np.inf) if task_type == "classification" else val_metrics.get("mae", np.inf)
        improved = score > best_score if task_type == "classification" else score < best_score
        if improved:
            best_score = float(score)
            best_epoch = epoch
            stale = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    metrics = evaluate(model, test_loader, task_type, device, y_mean, y_std)
    status_counts = Counter(g.get("status", "unknown") for g in graphs.values())
    ckpt_dir = Path("checkpoints") / args.run_name
    art_dir = Path("artifacts") / args.run_name
    ensure_dirs(ckpt_dir, art_dir)
    ckpt_path = ckpt_dir / f"{label}_seed_{seed}.pt"
    torch.save({"model_state": best_state, "args": vars(args), "task": label, "seed": seed, "y_mean": y_mean, "y_std": y_std}, ckpt_path)
    row: dict[str, Any] = {
        "task": label,
        "task_type": task_type,
        "feature": f"{args.tier}_ECFP_fusion" if args.use_ecfp else args.tier,
        "model": "DistanceMPNN3D_ECFP" if args.use_ecfp else "DistanceMPNN3D",
        "seed": seed,
        "split_seed": split_seed,
        "gpu": int(job["gpu"]),
        "train_n": len(train_examples),
        "test_n": len(test_examples),
        "epochs_ran": best_epoch,
        "best_val_score": best_score,
        "wall_time_s": time.time() - t0,
        "checkpoint": str(ckpt_path),
    }
    row.update(metrics)
    row.update({f"graph_status_{k}": int(v) for k, v in sorted(status_counts.items())})
    out_path = art_dir / f"{label}_seed_{seed}.json"
    write_json(out_path, row)
    return row


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in ["mae", "rmse", "spearman", "auroc", "auprc", "zero_one_risk"] if c in df.columns]
    if not len(df) or not metric_cols:
        return pd.DataFrame()
    summary = df.groupby(["task", "task_type", "feature", "model"], dropna=False)[metric_cols].agg(["mean", "std"])
    summary.columns = ["_".join(col).rstrip("_") for col in summary.columns.to_flat_index()]
    return summary.reset_index()


def run_subprocess_job(cmd: list[str], env: dict[str, str], log_path: Path) -> dict[str, Any]:
    ensure_dirs(log_path.parent)
    started = time.time()
    proc = subprocess.run(cmd, text=True, capture_output=True, env=env, check=False)
    log_path.write_text(
        "\n".join(["CMD: " + " ".join(cmd), f"RETURN_CODE: {proc.returncode}", "STDOUT:", proc.stdout, "STDERR:", proc.stderr]),
        encoding="utf-8",
    )
    task = cmd[cmd.index("--task") + 1]
    seed = int(cmd[cmd.index("--seed") + 1])
    if proc.returncode != 0:
        return {"task": task, "seed": seed, "returncode": proc.returncode, "wall_time_s": time.time() - started, "error": proc.stderr[-2000:]}
    out_path = Path("artifacts") / cmd[cmd.index('--run-name') + 1] / f"{task}_seed_{seed}.json"
    row = json.loads(out_path.read_text(encoding="utf-8"))
    row["returncode"] = 0
    return row


def manager(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    split_seed = int(cfg.get("seed", 2027))
    seeds = args.seeds or [int(s) for s in cfg.get("seeds", [split_seed])]
    selected = set(args.tasks or [])
    ensure_dirs("reports/tables", Path("artifacts") / args.run_name, Path("logs") / args.run_name, "data/processed/learned3d_graphs")
    task_cfgs = []
    status_rows = []
    for task in cfg.get("tasks", []):
        label = task_label(task)
        if selected and label not in selected and task.get("name") not in selected:
            continue
        task_cfgs.append(task)
        split = load_task(task, cache=cfg.get("tdc_cache", "data/cache/tdc"), external_cache=cfg.get("external_cache", "data/cache/external"), seed=split_seed)
        train_df = select_rows(split["train"], split_seed, cfg.get("sample_n"), is_test=False)
        test_df = select_rows(split["test"], split_seed, cfg.get("sample_n"), is_test=True)
        smiles = pd.concat([train_df["smiles"], test_df["smiles"]]).drop_duplicates().astype(str).tolist()
        graphs = build_graph_cache(smiles, label, args.tier, cfg, split_seed, args.timeout_s)
        counts = Counter(g.get("status", "unknown") for g in graphs.values())
        for status, n in sorted(counts.items()):
            status_rows.append({"task": label, "tier": args.tier, "status": status, "n": int(n)})
    status_df = pd.DataFrame(status_rows)
    status_df.to_csv(f"reports/tables/table_step4_{args.run_name}_status.csv", index=False)
    Path(f"reports/tables/table_step4_{args.run_name}_status.md").write_text(status_df.to_markdown(index=False), encoding="utf-8")
    jobs = []
    gpu_ids = args.gpus
    if gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else [-1]
    if not gpu_ids:
        gpu_ids = [-1]
    for task in task_cfgs:
        for seed in seeds:
            jobs.append({"task_cfg": task, "seed": int(seed)})
    pending = deque(jobs)
    available = deque(gpu_ids)
    rows = []
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as ex:
        running = {}
        while pending or running:
            while pending and available:
                gpu = available.popleft()
                job = pending.popleft()
                label = task_label(job["task_cfg"])
                cmd = [
                    sys.executable,
                    "experiments/geometric_network.py",
                    "--config", args.config,
                    "--tier", args.tier,
                    "--run-name", args.run_name,
                    "--epochs", str(args.epochs),
                    "--patience", str(args.patience),
                    "--batch-size", str(args.batch_size),
                    "--hidden", str(args.hidden),
                    "--layers", str(args.layers),
                    "--rbf", str(args.rbf),
                    "--ecfp-radius", str(args.ecfp_radius),
                    "--ecfp-bits", str(args.ecfp_bits),
                    "--cutoff", str(args.cutoff),
                    "--lr", str(args.lr),
                    "--weight-decay", str(args.weight_decay),
                    "--worker",
                    "--task", label,
                    "--seed", str(job["seed"]),
                    "--gpu", str(gpu),
                ]
                if args.use_ecfp:
                    cmd.append("--use-ecfp")
                env = os.environ.copy()
                for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RDKIT_NUM_THREADS"]:
                    env[key] = "1"
                log_path = Path("logs") / args.run_name / f"{label}_seed_{job['seed']}.log"
                fut = ex.submit(run_subprocess_job, cmd, env, log_path)
                running[fut] = gpu
            done, _ = wait(running.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                gpu = running.pop(fut)
                available.append(gpu)
                rows.append(fut.result())
                pd.DataFrame(rows).to_csv(f"reports/tables/table_step4_{args.run_name}.partial.csv", index=False)
    df = pd.DataFrame(rows).sort_values(["task", "seed"]).reset_index(drop=True)
    df.to_csv(f"reports/tables/table_step4_{args.run_name}_dev6.csv", index=False)
    Path(f"reports/tables/table_step4_{args.run_name}_dev6.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    summary = summarize(df)
    if len(summary):
        summary.to_csv(f"reports/tables/table_step4_{args.run_name}_dev6_summary.csv", index=False)
        Path(f"reports/tables/table_step4_{args.run_name}_dev6_summary.md").write_text(summary.to_markdown(index=False), encoding="utf-8")
    write_json(f"artifacts/{args.run_name}_jobs.json", rows)
    print(df.to_markdown(index=False))
    if len(summary):
        print(summary.to_markdown(index=False))


def worker(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    selected = None
    for task in cfg.get("tasks", []):
        label = task_label(task)
        if label == args.task or task.get("name") == args.task:
            selected = task
            break
    if selected is None:
        raise RuntimeError(f"Task not found: {args.task}")
    row = train_one({"task_cfg": selected, "seed": int(args.seed), "gpu": int(args.gpu)}, args, cfg)
    print(json.dumps(row, indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    if args.worker:
        worker(args)
    else:
        manager(args)


if __name__ == "__main__":
    main()