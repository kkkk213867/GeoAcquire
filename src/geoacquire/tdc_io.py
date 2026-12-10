from __future__ import annotations

import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from geoacquire.chem import canonicalize
from geoacquire.utils import ensure_dirs


TASK_CLASS_HINTS = {
    "Solubility_AqSolDB": "ADME",
    "HydrationFreeEnergy_FreeSolv": "ADME",
    "Lipophilicity_AstraZeneca": "ADME",
    "BBB_Martins": "ADME",
    "Bioavailability_Ma": "ADME",
    "Caco2_Wang": "ADME",
    "PPBR_AZ": "ADME",
    "VDss_Lombardo": "ADME",
    "CYP2C9_Veith": "Tox",
    "hERG": "Tox",
}


def task_label(task: str | dict[str, Any]) -> str:
    if isinstance(task, str):
        return task
    return str(task.get("alias") or task.get("name"))


def _normalize_split(split: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {}
    for key, df in split.items():
        if not isinstance(df, pd.DataFrame):
            continue
        d = df.copy()
        if "Drug" in d.columns and "smiles" not in d.columns:
            d = d.rename(columns={"Drug": "smiles"})
        if "Y" in d.columns and "y" not in d.columns:
            d = d.rename(columns={"Y": "y"})
        out[key] = d
    return out


def load_single_task(
    name: str, cache: str | Path, seed: int = 2027, tdc_class: str | None = None
) -> dict[str, pd.DataFrame]:
    """Load a TDC single-prediction task with scaffold split.

    PyTDC APIs have changed across releases. This wrapper keeps the imports local
    and tries the common ADME/Tox/QM classes first.
    """
    cache = str(cache)
    errors: list[str] = []
    class_order = []
    hint = tdc_class or TASK_CLASS_HINTS.get(name)
    if hint:
        class_order.append(hint)
    class_order.extend([c for c in ["ADME", "Tox", "QM"] if c not in class_order])
    for cls_name in class_order:
        try:
            if cls_name == "ADME":
                from tdc.single_pred import ADME as Cls
            elif cls_name == "Tox":
                from tdc.single_pred import Tox as Cls
            else:
                from tdc.single_pred import QM as Cls
            data = Cls(name=name, path=cache)
            try:
                split = data.get_split(method="scaffold", seed=seed)
            except TypeError:
                split = data.get_split(seed=seed)
            norm = _normalize_split(split)
            if "train" in norm and "valid" in norm and "test" in norm:
                return norm
        except Exception as exc:
            errors.append(f"{cls_name}:{type(exc).__name__}:{exc}")
    raise RuntimeError(f"Could not load TDC task {name}. Tried {errors}")


def load_task(
    task: str | dict[str, Any],
    cache: str | Path = "data/cache/tdc",
    seed: int = 2027,
    external_cache: str | Path = "data/cache/external",
) -> dict[str, pd.DataFrame]:
    """Load a configured development task and return train/valid/test frames."""
    if isinstance(task, str):
        spec: dict[str, Any] = {"name": task, "source": "tdc"}
    else:
        spec = dict(task)
    source = str(spec.get("source", "tdc")).lower()
    name = str(spec["name"])
    if source == "tdc":
        split = load_single_task(name, cache=cache, seed=seed, tdc_class=spec.get("tdc_class"))
    elif source == "moleculenet_esol":
        split = load_moleculenet_esol(spec, external_cache=external_cache, seed=seed)
    elif source == "moleculenet_csv":
        split = load_moleculenet_csv(spec, external_cache=external_cache, seed=seed)
    elif source == "qmugs_summary_stream":
        split = load_qmugs_dipole_sample(spec, external_cache=external_cache, seed=seed)
    else:
        raise ValueError(f"Unsupported task source {source!r} for {name}")
    policy = spec.get("correct_parent_leakage")
    if policy:
        split, _ = correct_parent_leakage(split, policy=str(policy))
    return split


def _canonical_no_h(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def _download_file(url: str, path: Path) -> None:
    ensure_dirs(path.parent)
    if path.exists() and path.stat().st_size > 0:
        return
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    with _urlopen(url, timeout=180) as r, tmp_path.open("wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp_path.replace(path)


def _urlopen(url: str, timeout: int = 120):
    request = urllib.request.Request(url, headers={"User-Agent": "GeoAcquire/0.1"})
    return urllib.request.urlopen(request, timeout=timeout)


def load_moleculenet_esol(
    spec: dict[str, Any], external_cache: str | Path, seed: int
) -> dict[str, pd.DataFrame]:
    cache_dir = Path(external_cache) / "moleculenet"
    path = cache_dir / "delaney-processed.csv"
    _download_file(str(spec["url"]), path)
    df = pd.read_csv(path)
    smiles_col = str(spec.get("smiles_col", "smiles"))
    y_col = str(spec.get("y_col", "measured log solubility in mols per litre"))
    out = pd.DataFrame({"smiles": df[smiles_col], "y": pd.to_numeric(df[y_col], errors="coerce")})
    out["smiles"] = out["smiles"].map(_canonical_no_h)
    out = out.dropna(subset=["smiles", "y"]).drop_duplicates(subset=["smiles"]).reset_index(drop=True)
    return scaffold_group_split(out, seed=seed)


def load_moleculenet_csv(
    spec: dict[str, Any], external_cache: str | Path, seed: int
) -> dict[str, pd.DataFrame]:
    """Load a frozen single-target MoleculeNet CSV with auditable cleaning."""
    cache_dir = Path(external_cache) / "moleculenet"
    filename = str(spec.get("cache_file") or Path(str(spec["url"])).name)
    path = cache_dir / filename
    _download_file(str(spec["url"]), path)
    df = pd.read_csv(path)
    smiles_col = str(spec["smiles_col"])
    y_col = str(spec["y_col"])
    missing = [column for column in (smiles_col, y_col) if column not in df.columns]
    if missing:
        raise RuntimeError(f"Missing configured columns {missing} in {path}; got {list(df.columns)}")

    raw_n = int(len(df))
    rows: list[dict[str, Any]] = []
    invalid_n = 0
    nonbinary_n = 0
    for raw_smiles, raw_y in zip(df[smiles_col], df[y_col]):
        y = pd.to_numeric(pd.Series([raw_y]), errors="coerce").iloc[0]
        if not np.isfinite(y):
            invalid_n += 1
            continue
        if float(y) not in (0.0, 1.0):
            nonbinary_n += 1
            continue
        canonical = _canonical_no_h(str(raw_smiles))
        if canonical is None:
            invalid_n += 1
            continue
        _, _, parent_id = canonicalize(canonical)
        if not parent_id:
            invalid_n += 1
            continue
        rows.append({"smiles": canonical, "y": int(y), "parent_inchikey": parent_id})
    clean = pd.DataFrame(rows)
    if clean.empty:
        raise RuntimeError(f"No valid binary rows loaded from {path}")

    grouped = clean.groupby("parent_inchikey", sort=False)["y"].nunique()
    conflicting_ids = set(grouped[grouped > 1].index.astype(str))
    conflicting_rows = int(clean["parent_inchikey"].isin(conflicting_ids).sum())
    clean = clean[~clean["parent_inchikey"].isin(conflicting_ids)].copy()
    before_dedup = len(clean)
    clean = clean.drop_duplicates(subset=["parent_inchikey"], keep="first").reset_index(drop=True)
    duplicate_rows = int(before_dedup - len(clean))

    denylist_path = spec.get("exclude_parent_ids_path")
    historical_overlap_rows = 0
    if denylist_path:
        deny = pd.read_csv(str(denylist_path))
        if "parent_inchikey" not in deny:
            raise RuntimeError(f"Denylist {denylist_path} lacks parent_inchikey")
        blocked = set(deny["parent_inchikey"].dropna().astype(str))
        historical_overlap_rows = int(clean["parent_inchikey"].isin(blocked).sum())
        clean = clean[~clean["parent_inchikey"].isin(blocked)].reset_index(drop=True)

    final = clean[["smiles", "y"]].copy()
    split = scaffold_group_split(final, seed=seed)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    audit = {
        "task": task_label(spec),
        "source_url": str(spec["url"]),
        "source_path": str(path),
        "source_sha256": digest,
        "raw_rows": raw_n,
        "invalid_or_missing_rows": invalid_n,
        "nonbinary_rows": nonbinary_n,
        "conflicting_label_rows_removed": conflicting_rows,
        "same_label_duplicate_rows_removed": duplicate_rows,
        "historical_overlap_rows_removed": historical_overlap_rows,
        "final_rows": int(len(final)),
        "positive_rows": int(final["y"].sum()),
        "negative_rows": int((1 - final["y"]).sum()),
        "split_seed": int(seed),
        "split_counts": {name: int(len(part)) for name, part in split.items()},
    }
    audit_path = cache_dir / f"{task_label(spec)}_step58_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    return split


def load_qmugs_dipole_sample(
    spec: dict[str, Any], external_cache: str | Path, seed: int
) -> dict[str, pd.DataFrame]:
    cache_dir = Path(external_cache) / "qmugs"
    ensure_dirs(cache_dir)
    n = int(spec.get("sample_molecules", 5000))
    conf_id = str(spec.get("conf_id", "conf_00"))
    target_col = str(spec.get("target_col", "DFT_DIPOLE_TOT"))
    sample_path = cache_dir / f"qmugs_{target_col}_{conf_id}_{n}.csv"
    if sample_path.exists() and sample_path.stat().st_size > 0:
        df = pd.read_csv(sample_path)
    else:
        rows: list[dict[str, Any]] = []
        url = str(spec["url"])
        with _urlopen(url, timeout=120) as response:
            text_stream = io.TextIOWrapper(response, encoding="utf-8", newline="")
            reader = csv.DictReader(text_stream)
            for row in reader:
                if row.get("conf_id") != conf_id:
                    continue
                smi = _canonical_no_h(str(row.get("smiles", "")))
                y_raw = row.get(target_col)
                if not smi or y_raw in (None, ""):
                    continue
                try:
                    y = float(y_raw)
                except ValueError:
                    continue
                rows.append({"chembl_id": row.get("chembl_id"), "smiles": smi, "y": y})
                if len(rows) >= n:
                    break
        if len(rows) < max(100, n // 10):
            raise RuntimeError(f"Only collected {len(rows)} QMugs rows from streamed summary")
        df = pd.DataFrame(rows).drop_duplicates(subset=["smiles"]).reset_index(drop=True)
        df.to_csv(sample_path, index=False)
    return scaffold_group_split(df[["smiles", "y"]], seed=seed)


def scaffold_group_split(
    df: pd.DataFrame,
    seed: int,
    train_frac: float = 0.7,
    valid_frac: float = 0.1,
) -> dict[str, pd.DataFrame]:
    clean = df.dropna(subset=["smiles", "y"]).copy().reset_index(drop=True)
    groups = []
    for i, smi in enumerate(clean["smiles"].astype(str)):
        mol, _, inchikey = canonicalize(smi)
        scaf = scaffold_smiles(smi)
        groups.append(scaf or inchikey or f"row_{i}")
    clean["_split_group"] = groups
    group_sizes = clean.groupby("_split_group", sort=False).size().reset_index(name="n")
    rng = np.random.default_rng(seed)
    group_sizes = group_sizes.iloc[rng.permutation(len(group_sizes))].reset_index(drop=True)
    n_total = len(clean)
    targets = {
        "train": train_frac * n_total,
        "valid": valid_frac * n_total,
        "test": (1.0 - train_frac - valid_frac) * n_total,
    }
    assigned: dict[str, list[str]] = {"train": [], "valid": [], "test": []}
    counts = {k: 0 for k in assigned}
    for _, row in group_sizes.sort_values("n", ascending=False).iterrows():
        split_name = min(targets, key=lambda k: counts[k] / max(targets[k], 1.0))
        assigned[split_name].append(str(row["_split_group"]))
        counts[split_name] += int(row["n"])
    out = {}
    for split_name, keys in assigned.items():
        part = clean[clean["_split_group"].isin(keys)].drop(columns=["_split_group"]).copy()
        out[split_name] = part.reset_index(drop=True)
    return out


def correct_parent_leakage(
    split: dict[str, pd.DataFrame], policy: str = "drop_train_valid_seen_in_test"
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    if policy != "drop_train_valid_seen_in_test":
        raise ValueError(f"Unsupported parent leakage policy {policy!r}")
    out = {k: v.copy() for k, v in split.items()}
    before = {k: len(v) for k, v in out.items()}
    test_ids, _ = split_molecule_sets(out.get("test", pd.DataFrame()))
    train_ids, _ = split_molecule_sets(out.get("train", pd.DataFrame()))
    if "train" in out:
        out["train"] = _drop_parent_ids(out["train"], test_ids)
    if "valid" in out:
        out["valid"] = _drop_parent_ids(out["valid"], test_ids | train_ids)
    after = {k: len(v) for k, v in out.items()}
    report = {f"{k}_dropped": int(before.get(k, 0) - after.get(k, 0)) for k in before}
    return out, report


def _drop_parent_ids(df: pd.DataFrame, blocked_ids: set[str]) -> pd.DataFrame:
    if not blocked_ids or "smiles" not in df:
        return df.copy().reset_index(drop=True)
    keep = []
    for smi in df["smiles"].astype(str):
        _, _, inchikey = canonicalize(smi)
        keep.append(inchikey not in blocked_ids if inchikey else True)
    return df.loc[keep].reset_index(drop=True)


def split_summary(name: str, split: dict[str, pd.DataFrame]) -> dict[str, Any]:
    rows: dict[str, Any] = {"task": name}
    ids: dict[str, set[str]] = {}
    scaffolds: dict[str, set[str]] = {}
    for key, df in split.items():
        rows[f"{key}_n"] = int(len(df))
        rows[f"{key}_valid_smiles"] = int(df["smiles"].notna().sum()) if "smiles" in df else None
        rows[f"{key}_y_missing"] = int(df["y"].isna().sum()) if "y" in df else None
        mol_ids, scafs = split_molecule_sets(df)
        ids[key] = mol_ids
        scaffolds[key] = scafs
        rows[f"{key}_unique_parent_inchikey"] = len(mol_ids)
        rows[f"{key}_unique_scaffold"] = len(scafs)
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        if a in ids and b in ids:
            rows[f"{a}_{b}_parent_overlap"] = len(ids[a] & ids[b])
            rows[f"{a}_{b}_scaffold_overlap"] = len(scaffolds[a] & scaffolds[b])
    return rows


def scaffold_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)
    except Exception:
        return None


def split_molecule_sets(df: pd.DataFrame) -> tuple[set[str], set[str]]:
    mol_ids: set[str] = set()
    scaffolds: set[str] = set()
    if "smiles" not in df:
        return mol_ids, scaffolds
    for smi in df["smiles"].dropna().astype(str):
        _, _, inchikey = canonicalize(smi)
        if inchikey:
            mol_ids.add(inchikey)
        scaf = scaffold_smiles(smi)
        if scaf:
            scaffolds.add(scaf)
    return mol_ids, scaffolds
