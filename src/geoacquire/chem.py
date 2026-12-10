from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors

ALLOWED_ORGANIC_ATOMIC_NUMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}


@dataclass
class ConformerSummary:
    smiles: str
    canonical_smiles: str | None
    inchikey: str | None
    status: str
    n_embedded: int = 0
    n_optimized: int = 0
    n_kept: int = 0
    force_field: str | None = None
    min_energy: float | None = None
    median_energy: float | None = None
    energy_span: float | None = None
    error: str | None = None


def stable_int(text: str, modulo: int = 2_147_483_647) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16) % modulo


def mol_from_smiles(smiles: str) -> Chem.Mol | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def is_protocol_organic(mol: Chem.Mol, max_heavy_atoms: int = 60) -> bool:
    if mol.GetNumHeavyAtoms() > max_heavy_atoms:
        return False
    return all(atom.GetAtomicNum() in ALLOWED_ORGANIC_ATOMIC_NUMS for atom in mol.GetAtoms())


def is_smoke_safe_molecule(mol: Chem.Mol) -> bool:
    """Keep Step 0 focused on pipeline health, not hard conformer stress cases."""
    if not is_protocol_organic(mol, max_heavy_atoms=35):
        return False
    if Lipinski.NumRotatableBonds(mol) > 8:
        return False
    if rdMolDescriptors.CalcNumRings(mol) > 6:
        return False
    ring_info = mol.GetRingInfo()
    if any(len(ring) >= 12 for ring in ring_info.AtomRings()):
        return False
    return True


def canonicalize(smiles: str) -> tuple[Chem.Mol | None, str | None, str | None]:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None, None, None
    can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    inchikey = Chem.MolToInchiKey(mol) if mol.GetNumAtoms() else None
    return mol, can, inchikey


def rdkit_descriptor_row(smiles: str) -> dict[str, float | int | str | None]:
    mol, can, inchikey = canonicalize(smiles)
    row: dict[str, float | int | str | None] = {
        "smiles": smiles,
        "canonical_smiles": can,
        "inchikey": inchikey,
        "valid": int(mol is not None),
    }
    if mol is None:
        return row
    row.update(
        {
            "mol_wt": float(Descriptors.MolWt(mol)),
            "logp": float(Descriptors.MolLogP(mol)),
            "tpsa": float(Descriptors.TPSA(mol)),
            "heavy_atoms": int(mol.GetNumHeavyAtoms()),
            "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
            "rings": int(rdMolDescriptors.CalcNumRings(mol)),
            "aromatic_rings": int(Lipinski.NumAromaticRings(mol)),
            "hbd": int(Lipinski.NumHDonors(mol)),
            "hba": int(Lipinski.NumHAcceptors(mol)),
            "formal_charge": int(sum(a.GetFormalCharge() for a in mol.GetAtoms())),
        }
    )
    return row


def descriptor_frame(smiles: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame(rdkit_descriptor_row(s) for s in smiles)


def morgan_features(smiles: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    arr = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        np_arr = np.zeros((n_bits,), dtype=np.int8)
        Chem.DataStructs.ConvertToNumpyArray(fp, np_arr)
        arr[i] = np_arr
    return arr


def _optimize(mol: Chem.Mol, conf_ids: list[int], max_iters: int) -> tuple[list[float], str]:
    energies: list[float] = []
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if props is not None:
        for cid in conf_ids:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            if ff is None:
                continue
            ff.Minimize(maxIts=max_iters)
            energies.append(float(ff.CalcEnergy()))
        return energies, "MMFF94s"
    if not AllChem.UFFHasAllMoleculeParams(mol):
        raise ValueError("MMFF94s and UFF parameters unavailable")
    for cid in conf_ids:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
        if ff is None:
            continue
        ff.Minimize(maxIts=max_iters)
        energies.append(float(ff.CalcEnergy()))
    return energies, "UFF"


def _rmsd_prune(mol: Chem.Mol, conf_ids: list[int], energies: list[float], cutoff: float) -> list[int]:
    ordered = [cid for _, cid in sorted(zip(energies, conf_ids), key=lambda x: x[0])]
    keep: list[int] = []
    for cid in ordered:
        if all(AllChem.GetBestRMS(mol, mol, cid, kept) >= cutoff for kept in keep):
            keep.append(cid)
    return keep


def generate_conformer_summary(
    smiles: str,
    seed: int,
    initial_confs: int = 20,
    keep_confs: int = 10,
    rmsd_cutoff: float = 0.75,
    max_mmff_iters: int = 500,
    use_random_coords: bool = True,
) -> dict:
    base_mol, can, inchikey = canonicalize(smiles)
    if base_mol is None:
        return asdict(ConformerSummary(smiles, None, None, status="invalid_smiles"))
    if not is_protocol_organic(base_mol):
        return asdict(
            ConformerSummary(
                smiles,
                can,
                inchikey,
                status="outside_protocol_chemistry",
                error="non-organic element or too many heavy atoms",
            )
        )
    try:
        mol = Chem.AddHs(base_mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.useRandomCoords = bool(use_random_coords)
        params.maxIterations = 1000
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=initial_confs, params=params))
        if not conf_ids:
            return asdict(
                ConformerSummary(smiles, can, inchikey, status="embed_failed", error="no_conf")
            )
        energies, ff_name = _optimize(mol, conf_ids, max_mmff_iters)
        if not energies:
            return asdict(
                ConformerSummary(smiles, can, inchikey, status="opt_failed", n_embedded=len(conf_ids))
            )
        pruned = _rmsd_prune(mol, conf_ids[: len(energies)], energies, rmsd_cutoff)[:keep_confs]
        return asdict(
            ConformerSummary(
                smiles=smiles,
                canonical_smiles=can,
                inchikey=inchikey,
                status="ok",
                n_embedded=len(conf_ids),
                n_optimized=len(energies),
                n_kept=len(pruned),
                force_field=ff_name,
                min_energy=float(np.min(energies)),
                median_energy=float(np.median(energies)),
                energy_span=float(np.max(energies) - np.min(energies)),
            )
        )
    except Exception as exc:
        return asdict(
            ConformerSummary(
                smiles=smiles,
                canonical_smiles=can,
                inchikey=inchikey,
                status="error",
                error=f"{type(exc).__name__}:{exc}",
            )
        )


def load_smoke_smiles(n: int) -> list[str]:
    candidates: list[str] = []
    data_dir = Path(RDConfig.RDDataDir)
    for path in data_dir.rglob("*.smi"):
        try:
            for line in path.read_text(errors="ignore").splitlines():
                smi = line.split()[0] if line.strip() else ""
                mol = mol_from_smiles(smi)
                if mol is not None and is_smoke_safe_molecule(mol):
                    candidates.append(smi)
                if len(candidates) >= n:
                    return candidates[:n]
        except Exception:
            continue
    fallback = [
        "CCO",
        "CC(=O)O",
        "c1ccccc1",
        "CCN(CC)CC",
        "CC(C)Oc1ccc(cc1)C(=O)O",
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "CCOC(=O)c1ccc(N)cc1",
        "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)(C)NCC(O)c1ccc(O)c(O)c1",
    ]
    out: list[str] = []
    for i in range(n):
        out.append(fallback[i % len(fallback)])
    if len(candidates) < n:
        candidates.extend(out[: n - len(candidates)])
    return candidates[:n]
