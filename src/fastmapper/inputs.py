"""Validate CSV identity, stereochemistry and the reference coordinate frame."""

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rdkit import Chem

from .atoms import explicit, heavy_view, matches_declaration


@dataclass
class Series:
    ids: list[str]
    mols: list[Chem.Mol]
    ref: int
    aliases: dict[str, str]
    undefined: set[int]
    stereo_notes: dict[int, dict[str, list[str]]] = field(default_factory=dict)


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


def _has_clear_geometry(bond, xyz):
    """Require unambiguous directions at both ends in the supplied coordinates."""
    begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    axis = xyz[end] - xyz[begin]
    axis /= np.linalg.norm(axis)
    # Conservative project heuristic. Reject nearly axial substituents and
    # directions more than 30 degrees from a common double-bond plane.
    limit = np.cos(np.pi / 6)
    sides = []
    for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
        others = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() not in (begin, end)]
        if len(others) not in (1, 2):
            return False
        delta = xyz[others] - xyz[atom.GetIdx()]
        radial = delta - np.outer(delta @ axis, axis)
        lengths = np.linalg.norm(radial, axis=1)
        if np.any(lengths < 0.5 * np.linalg.norm(delta, axis=1)):
            return False
        directions = radial / lengths[:, None]
        if len(others) == 2 and directions[0] @ directions[1] > -limit:
            return False
        sides.append(directions)
    return np.all(np.abs(sides[0] @ sides[1].T) >= limit)


def _recover_either(ref, xyz):
    """Recover crossed double bonds from the SDF before adding any missing H."""
    eligible = [
        b.GetIdx()
        for b in ref.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE
        and b.GetStereo() == Chem.BondStereo.STEREOANY
        and _has_clear_geometry(b, xyz)
    ]
    if not eligible:
        return []
    observed = Chem.Mol(ref)
    for i in eligible:
        bond = observed.GetBondWithIdx(i)
        bond.SetBondDir(Chem.BondDir.NONE)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.AssignStereochemistryFrom3D(observed)
    recovered = []
    for i in eligible:
        observed_bond = observed.GetBondWithIdx(i)
        if observed_bond.GetStereo() in (Chem.BondStereo.STEREOANY, Chem.BondStereo.STEREONONE):
            continue
        bond = ref.GetBondWithIdx(i)
        bond.SetBondDir(Chem.BondDir.NONE)
        bond.SetStereoAtoms(*observed_bond.GetStereoAtoms())
        bond.SetStereo(observed_bond.GetStereo())
        recovered.append(i)
    if recovered:
        # Legacy perception uses the adjacent directions when removing H.
        Chem.SetDoubleBondNeighborDirections(ref)
    return recovered


def _atom_label(atom):
    return f"{atom.GetSymbol()}[{atom.GetIdx()}]"


def _bond_label(bond):
    link = "=" if bond.GetBondType() == Chem.BondType.DOUBLE else "-"
    return f"bond {_atom_label(bond.GetBeginAtom())}{link}{_atom_label(bond.GetEndAtom())}"


def _check_isotope_stereo(full, origin):
    # Some RDKit versions leave both slash directions but discard E/Z when
    # the two substituents at one end differ only by hydrogen isotope.
    directions = (Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT)
    for bond in full.GetBonds():
        if (
            bond.GetBondType() != Chem.BondType.DOUBLE
            or bond.GetStereo() != Chem.BondStereo.STEREONONE
        ):
            continue
        ends = bond.GetBeginAtom(), bond.GetEndAtom()
        if not all(any(b.GetBondDir() in directions for b in a.GetBonds()) for a in ends):
            continue
        for atom in ends:
            labels = {n.GetIsotope() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1}
            if len(labels) > 1:
                raise ValueError(
                    f"{origin}: RDKit lost hydrogen isotope E/Z at {_bond_label(bond)}. "
                    "Use a stereo perception mode that preserves this assignment."
                )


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
    recovered = _recover_either(ref, xyz)
    return explicit(ref), recovered


def read_series(csv_path: Path, sdf_path: Path, reference_id: str | None = None) -> Series:
    ref, recovered = _read_reference(sdf_path)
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
            origin = f"CSV line {reader.line_num} ({name})"
            _validate(mol, origin)
            full = explicit(mol)
            if "/" in smiles or "\\" in smiles:
                _check_isotope_stereo(full, origin)
            # Canonical working order for a stable embedding independent of SMILES traversal.
            key = Chem.MolToSmiles(full)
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
    matches = [
        i
        for i, m in enumerate(mols)
        if (reference_id is None or ids[i] == reference_id) and matches_declaration(ref, m)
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
    notes = {}
    if recovered:
        notes[idx] = {"stereo_from_3d": [_bond_label(ref.GetBondWithIdx(i)) for i in recovered]}
    for i, mol in enumerate(mols):
        mol.SetProp("_Name", ids[i])
        sites = [
            _bond_label(mol.GetBondWithIdx(s.centeredOn))
            if str(s.type).startswith("Bond_")
            else "atom " + _atom_label(mol.GetAtomWithIdx(s.centeredOn))
            for s in Chem.FindPotentialStereo(mol)
            if s.specified != Chem.StereoSpecified.Specified
        ]
        if sites:
            undefined.add(i)
            notes.setdefault(i, {})["undefined_stereo_sites"] = sites
    return Series(ids, [heavy_view(m) for m in mols], idx, aliases, undefined, notes)
