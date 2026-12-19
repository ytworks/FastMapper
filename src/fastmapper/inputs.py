"""Validate CSV identity, stereochemistry and the reference coordinate frame."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem

from .atoms import explicit, heavy_view


@dataclass
class Series:
    ids: list[str]
    mols: list[Chem.Mol]
    ref: int
    aliases: dict[str, str]
    undefined: set[int]


def _validate(mol, origin):
    if (
        mol is None
        or mol.GetNumHeavyAtoms() < 3
        or len(Chem.GetMolFrags(mol)) != 1
        or any(a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    ):
        raise ValueError(
            f"{origin}: expected one valid, closed-shell molecule with >=3 heavy atoms"
        )
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1 and (atom.GetFormalCharge() != 0 or atom.GetDegree() != 1):
            raise ValueError(f"{origin}: only neutral terminal hydrogen atoms are supported")
        atom.SetAtomMapNum(0)


def _read_reference(path):
    with Chem.SDMolSupplier(str(path), removeHs=False) as supply:
        records = list(supply)
    if len(records) != 1:
        raise ValueError("Reference SDF must contain exactly one molecule")
    ref = records[0]
    _validate(ref, path)
    if not ref.GetNumConformers() or not ref.GetConformer().Is3D():
        raise ValueError("Reference SDF must contain a 3D pose")
    xyz = ref.GetConformer().GetPositions()
    if not np.isfinite(xyz).all() or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
        raise ValueError("Invalid reference coordinates or collinear reference")
    for bond in ref.GetBonds():
        if np.linalg.norm(xyz[bond.GetBeginAtomIdx()] - xyz[bond.GetEndAtomIdx()]) < 0.5:
            raise ValueError("Invalid reference geometry: coincident bonded atoms")
    return explicit(ref)


def read_series(csv_path: Path, sdf_path: Path, reference_id: str | None = None) -> Series:
    ref = _read_reference(sdf_path)
    rows, canonical, aliases = {}, {}, {}
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        for row in reader:
            if not row or not any(s.strip() for s in row):
                continue
            if len(row) < 2:
                raise ValueError(f"CSV line {reader.line_num}: expected ID,SMILES")
            name, smiles = (part.strip() for part in row[:2])
            if not rows and smiles.lower() in {"smiles", "canonical_smiles", "isomeric_smiles"}:
                continue
            if not name or any(c in name for c in "\r\n\0") or name in rows:
                raise ValueError(
                    f"CSV line {reader.line_num}: missing, duplicate or invalid ID {name!r}"
                )
            params = Chem.SmilesParserParams()
            params.parseName = False
            params.removeHs = False
            mol = Chem.MolFromSmiles(smiles, params)
            _validate(mol, f"CSV line {reader.line_num} ({name})")
            # Canonical working order for a stable embedding independent of SMILES traversal.
            key = Chem.MolToSmiles(explicit(mol))
            mol = explicit(Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(mol)), params))
            if key in canonical:
                aliases[name] = canonical[key]
            else:
                canonical[key] = name
            rows[name] = mol
    if len(canonical) < 2:
        raise ValueError("Need at least two distinct ligands")
    ids = list(canonical.values())
    mols = [rows[name] for name in ids]
    exact = canonical.get(Chem.MolToSmiles(ref))
    if reference_id is not None:
        reference_id = aliases.get(reference_id, reference_id)
        if reference_id not in ids:
            raise ValueError("Unknown reference ID")
    elif exact:
        reference_id = exact
    # A 3D SDF may specify a configuration left open by the SMILES. Never
    # override an explicit configuration or silently change protonation.
    graph = Chem.MolToSmiles(ref, isomericSmiles=False)
    matches = [
        i
        for i, m in enumerate(mols)
        if (reference_id is None or ids[i] == reference_id)
        and graph == Chem.MolToSmiles(m, isomericSmiles=False)
        and ref.HasSubstructMatch(m, useChirality=True)
        and sorted(a.GetIsotope() for a in ref.GetAtoms())
        == sorted(a.GetIsotope() for a in m.GetAtoms())
    ]
    if len(matches) != 1:
        raise ValueError(
            "No unique match for reference SDF. Check protonation, stereo and --reference-id"
        )
    idx = matches[0]
    if exact and exact != ids[idx]:
        raise ValueError(
            f"Reference SDF matches {exact} exactly. Resolve duplicate structures in CSV"
        )
    mols[idx] = ref
    undefined = set()
    for i, mol in enumerate(mols):
        mol.SetProp("_Name", ids[i])
        if any(
            s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)
        ):
            undefined.add(i)
    return Series(ids, [heavy_view(m) for m in mols], idx, aliases, undefined)
