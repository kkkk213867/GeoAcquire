from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors3D

from geoacquire.chem import _optimize, _rmsd_prune, canonicalize, is_protocol_organic


SHAPE_DESCRIPTORS = [
    "asphericity",
    "eccentricity",
    "inertial_shape_factor",
    "npr1",
    "npr2",
    "pmi1",
    "pmi2",
    "pmi3",
    "radius_gyration",
    "spherocity",
]

GEOMETRY_FEATURE_COLUMNS = [
    "geom_ok",
    "geom_failed",
    "n_embedded",
    "n_optimized",
    "n_kept",
    "min_energy",
    "median_energy",
    "energy_span",
    "wall_time_s",
]
for _name in SHAPE_DESCRIPTORS:
    GEOMETRY_FEATURE_COLUMNS.extend([f"{_name}_mean", f"{_name}_std", f"{_name}_min", f"{_name}_max"])


@dataclass
class GeometryFeatureSummary:
    smiles: str
    canonical_smiles: str | None
    inchikey: str | None
    status: str
    geom_ok: int
    geom_failed: int
    n_embedded: int = 0
    n_optimized: int = 0
    n_kept: int = 0
    force_field: str | None = None
    min_energy: float | None = None
    median_energy: float | None = None
    energy_span: float | None = None
    wall_time_s: float = 0.0
    error: str | None = None


def _shape_row(mol: Chem.Mol, conf_id: int) -> dict[str, float]:
    return {
        "asphericity": float(Descriptors3D.Asphericity(mol, confId=conf_id)),
        "eccentricity": float(Descriptors3D.Eccentricity(mol, confId=conf_id)),
        "inertial_shape_factor": float(Descriptors3D.InertialShapeFactor(mol, confId=conf_id)),
        "npr1": float(Descriptors3D.NPR1(mol, confId=conf_id)),
        "npr2": float(Descriptors3D.NPR2(mol, confId=conf_id)),
        "pmi1": float(Descriptors3D.PMI1(mol, confId=conf_id)),
        "pmi2": float(Descriptors3D.PMI2(mol, confId=conf_id)),
        "pmi3": float(Descriptors3D.PMI3(mol, confId=conf_id)),
        "radius_gyration": float(Descriptors3D.RadiusOfGyration(mol, confId=conf_id)),
        "spherocity": float(Descriptors3D.SpherocityIndex(mol, confId=conf_id)),
    }


def _shape_summary(mol: Chem.Mol, conf_ids: list[int]) -> dict[str, float]:
    rows = [_shape_row(mol, cid) for cid in conf_ids]
    out: dict[str, float] = {}
    for name in SHAPE_DESCRIPTORS:
        values = np.asarray([r[name] for r in rows], dtype=float)
        out[f"{name}_mean"] = float(np.mean(values))
        out[f"{name}_std"] = float(np.std(values))
        out[f"{name}_min"] = float(np.min(values))
        out[f"{name}_max"] = float(np.max(values))
    return out


def _failure(
    smiles: str,
    canonical_smiles: str | None,
    inchikey: str | None,
    status: str,
    started: float,
    error: str | None = None,
) -> dict[str, Any]:
    row = asdict(
        GeometryFeatureSummary(
            smiles=smiles,
            canonical_smiles=canonical_smiles,
            inchikey=inchikey,
            status=status,
            geom_ok=0,
            geom_failed=1,
            wall_time_s=time.time() - started,
            error=error,
        )
    )
    for col in GEOMETRY_FEATURE_COLUMNS:
        row.setdefault(col, 0.0)
    return row


def generate_geometry_features(
    smiles: str,
    seed: int,
    initial_confs: int = 20,
    keep_confs: int = 10,
    rmsd_cutoff: float = 0.75,
    max_mmff_iters: int = 500,
    use_random_coords: bool = True,
) -> dict[str, Any]:
    started = time.time()
    base_mol, can, inchikey = canonicalize(smiles)
    if base_mol is None:
        return _failure(smiles, None, None, "invalid_smiles", started)
    if not is_protocol_organic(base_mol):
        return _failure(
            smiles,
            can,
            inchikey,
            "outside_protocol_chemistry",
            started,
            "non-organic element or too many heavy atoms",
        )
    try:
        mol = Chem.AddHs(base_mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.useRandomCoords = bool(use_random_coords)
        params.maxIterations = 1000
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=initial_confs, params=params))
        if not conf_ids:
            return _failure(smiles, can, inchikey, "embed_failed", started, "no_conf")
        energies, ff_name = _optimize(mol, conf_ids, max_mmff_iters)
        if not energies:
            return _failure(smiles, can, inchikey, "opt_failed", started, "no_energies")
        kept = _rmsd_prune(mol, conf_ids[: len(energies)], energies, rmsd_cutoff)[:keep_confs]
        if not kept:
            return _failure(smiles, can, inchikey, "rmsd_prune_empty", started)
        row: dict[str, Any] = asdict(
            GeometryFeatureSummary(
                smiles=smiles,
                canonical_smiles=can,
                inchikey=inchikey,
                status="ok",
                geom_ok=1,
                geom_failed=0,
                n_embedded=len(conf_ids),
                n_optimized=len(energies),
                n_kept=len(kept),
                force_field=ff_name,
                min_energy=float(np.min(energies)),
                median_energy=float(np.median(energies)),
                energy_span=float(np.max(energies) - np.min(energies)),
                wall_time_s=time.time() - started,
            )
        )
        row.update(_shape_summary(mol, kept))
        return row
    except Exception as exc:
        return _failure(smiles, can, inchikey, "error", started, f"{type(exc).__name__}:{exc}")
