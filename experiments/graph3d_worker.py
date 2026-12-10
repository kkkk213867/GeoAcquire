from __future__ import annotations

import json
import sys
import time
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from geoacquire.chem import _optimize, canonicalize, is_protocol_organic


def _fallback_graph(smiles: str, canonical_smiles: str | None, inchikey: str | None, status: str, z: list[int] | None, started: float, error: str | None = None) -> dict[str, Any]:
    if not z:
        z = [0]
    coords = [[0.0, 0.0, 0.0] for _ in z]
    return {
        "smiles": smiles,
        "canonical_smiles": canonical_smiles,
        "inchikey": inchikey,
        "status": status,
        "geom_ok": 0,
        "z": z,
        "coords": coords,
        "n_atoms": len(z),
        "wall_time_s": time.time() - started,
        "error": error,
    }


def generate_graph3d(
    smiles: str,
    seed: int,
    initial_confs: int = 1,
    max_mmff_iters: int = 300,
    use_random_coords: bool = True,
) -> dict[str, Any]:
    started = time.time()
    base_mol, can, inchikey = canonicalize(smiles)
    if base_mol is None:
        return _fallback_graph(smiles, None, None, "invalid_smiles", [0], started, "invalid_smiles")
    z = [int(atom.GetAtomicNum()) for atom in base_mol.GetAtoms()] or [0]
    if not is_protocol_organic(base_mol):
        return _fallback_graph(
            smiles,
            can,
            inchikey,
            "outside_protocol_chemistry",
            z,
            started,
            "non-organic element or too many heavy atoms",
        )
    try:
        mol = Chem.AddHs(base_mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.useRandomCoords = bool(use_random_coords)
        params.maxIterations = 1000
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=int(initial_confs), params=params))
        if not conf_ids:
            return _fallback_graph(smiles, can, inchikey, "embed_failed", z, started, "no_conf")
        energies, ff_name = _optimize(mol, conf_ids, int(max_mmff_iters))
        if not energies:
            return _fallback_graph(smiles, can, inchikey, "opt_failed", z, started, "no_energies")
        best_conf = conf_ids[int(np.argmin(np.asarray(energies, dtype=float)))]
        conf = mol.GetConformer(best_conf)
        n_heavy = base_mol.GetNumAtoms()
        coords = []
        for atom_idx in range(n_heavy):
            pos = conf.GetAtomPosition(atom_idx)
            coords.append([float(pos.x), float(pos.y), float(pos.z)])
        arr = np.asarray(coords, dtype=float)
        arr = arr - arr.mean(axis=0, keepdims=True)
        return {
            "smiles": smiles,
            "canonical_smiles": can,
            "inchikey": inchikey,
            "status": "ok",
            "geom_ok": 1,
            "z": z,
            "coords": arr.astype(float).tolist(),
            "n_atoms": len(z),
            "force_field": ff_name,
            "min_energy": float(np.min(energies)),
            "wall_time_s": time.time() - started,
            "error": None,
        }
    except Exception as exc:
        return _fallback_graph(smiles, can, inchikey, "error", z, started, f"{type(exc).__name__}:{exc}")


def main() -> None:
    payload = json.loads(sys.stdin.read())
    conf_cfg = dict(payload.get("conf_cfg", {}))
    conf_cfg.pop("per_molecule_timeout_s", None)
    conf_cfg.pop("keep_confs", None)
    conf_cfg.pop("rmsd_cutoff", None)
    row = generate_graph3d(payload["smiles"], seed=int(payload["seed"]), **conf_cfg)
    print(json.dumps(row, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()