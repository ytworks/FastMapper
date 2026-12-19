"""Constrained conformer generation in the receptor's coordinate frame."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial import cKDTree

_TABLE = Chem.GetPeriodicTable()
_SYMBOLS = {_TABLE.GetElementSymbol(i): i for i in range(1, 119)}
_WATER = {"HOH", "WAT", "DOD", "H2O", "TIP", "TP3"}
_SEVERE = 0.70
_CONTACT = 0.85


@dataclass
class Pocket:
    tree: cKDTree
    radii: np.ndarray
    excluded_residues: tuple[str, ...]


def _pdb_residues(path):
    """Read first-model heavy atoms without inferring any receptor bonds."""
    residues = defaultdict(dict)
    with path.open(encoding="utf-8", errors="replace") as stream:
        for n, line in enumerate(stream, 1):
            record = line[:6].strip()
            if record == "ENDMDL":
                break
            if record not in {"ATOM", "HETATM"} or line[17:20].strip() in _WATER:
                continue
            name, alt = line[12:16], line[16:17]
            symbol = line[76:78].strip().capitalize()
            if not symbol:
                # Right-justified names such as " CA " denote carbon.
                letters = name.lstrip("0123456789 ").strip()
                symbol = letters[:1] if record == "ATOM" or name.startswith(" ") else letters[:2]
                if symbol.capitalize() not in _SYMBOLS:
                    symbol = letters[:1]
                symbol = symbol.capitalize()
            if symbol in {"H", "D", "T"}:
                continue
            try:
                z = _SYMBOLS[symbol]
                xyz = tuple(float(line[i : i + 8]) for i in (30, 38, 46))
                occ = float(line[54:60].strip() or "1")
                if not np.isfinite((*xyz, occ)).all():
                    raise ValueError
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Invalid PDB atom at line {n} of {path}") from exc
            if occ <= 0:
                continue
            atoms = residues[record, line[17:27]]
            priority = (occ, alt == " ", alt == "A")
            if name not in atoms or priority > atoms[name][0]:
                atoms[name] = priority, xyz, z
    return residues


def read_pocket(path: Path, reference: Chem.Mol) -> Pocket:
    """Keep cofactors, excluding only HET residues coincident with the ligand."""
    ref_xyz = reference.GetConformer().GetPositions()
    ref_z = np.array([a.GetAtomicNum() for a in reference.GetAtoms()])
    ref_tree = cKDTree(ref_xyz)
    points, radii, excluded = [], [], []
    for (record, residue), atoms in _pdb_residues(path).items():
        _, xyz, elements = zip(*atoms.values())
        if record == "HETATM":
            dist, idx = ref_tree.query(xyz)
            same = np.unique(idx[(dist < 0.5) & (ref_z[idx] == elements)])
            if len(same) >= 0.75 * max(len(ref_xyz), len(xyz)):
                excluded.append(residue.strip())
                continue
        points.extend(xyz)
        radii.extend(_TABLE.GetRvdw(z) for z in elements)
    if not points:
        raise ValueError("PDB contains no usable receptor heavy atoms")
    tree = cKDTree(points)
    if tree.query(ref_xyz)[0].min() > 8.0:
        raise ValueError(
            "No receptor heavy atom within 8 Å of the reference. Check coordinate frames."
        )
    return Pocket(tree, np.asarray(radii), tuple(excluded))


def _contacts(xyz, radii, pocket):
    """Return close pairs, distances, and sums of van der Waals radii."""
    groups = pocket.tree.query_ball_point(xyz, radii + pocket.radii.max())
    ligand = np.repeat(np.arange(len(xyz)), [len(g) for g in groups])
    protein = np.concatenate(groups).astype(int)
    distances = np.linalg.norm(xyz[ligand] - pocket.tree.data[protein], axis=1)
    return ligand, protein, distances, radii[ligand] + pocket.radii[protein]


def _radii(mol):
    return np.array([_TABLE.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])


def assess_pose(mol: Chem.Mol, pocket: Pocket) -> dict:
    """Count severe heavy-atom overlaps in the supplied frame, without fitting."""
    xyz = mol.GetConformer().GetPositions()
    _, _, distances, sums = _contacts(xyz, _radii(mol), pocket)
    return {
        "clashes": int(np.count_nonzero(distances < _SEVERE * sums)),
        "overlap_sq": float(np.square(np.maximum(_CONTACT * sums - distances, 0)).sum()),
        "core_rmsd": 0.0,
    }


def _embed(mol, template, mapping, count, seed):
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.maxIterations = 16
    params.useRandomCoords = True
    frame = template.GetConformer()
    params.SetCoordMap({i: frame.GetAtomPosition(j) for i, j in mapping})
    try:
        ids = AllChem.EmbedMultipleConfs(mol, count, params)
    except (RuntimeError, ValueError):
        ids = ()
    if ids:
        return ids, "anchored"

    # Some experimental geometries conflict with distance geometry bounds.
    # Align a free conformer and apply the same absolute restraints during relaxation.
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.maxIterations = 40
    ids = AllChem.EmbedMultipleConfs(mol, count, params)
    for cid in ids:
        AllChem.AlignMol(mol, template, prbCid=cid, atomMap=mapping)
    return ids, "aligned"


def _relax(mol, cid, props, mapping, frame, pocket, radii):
    """Use fixed, zero-mass points for core tethers and short-range repulsion."""
    if props is None:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
        restrain = ff.UFFAddDistanceConstraint
    else:
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
        restrain = ff.MMFFAddDistanceConstraint
    for i, j in mapping:
        point = ff.AddExtraPoint(*frame[j], fixed=True) - 1
        restrain(i, point, False, 0.0, 0.0, 80.0)

    xyz = mol.GetConformer(cid).GetPositions()[: len(radii)]
    ligand, protein, distances, sums = _contacts(xyz, radii, pocket)
    for k in np.flatnonzero(distances < _CONTACT * sums + 0.5):
        point = ff.AddExtraPoint(*pocket.tree.data[protein[k]], fixed=True) - 1
        restrain(int(ligand[k]), point, False, _CONTACT * sums[k], 100.0, 30.0)
    ff.Initialize()
    converged = ff.Minimize(maxIts=600) == 0
    return ff.CalcEnergy(), converged


def _stereo_ok(mol):
    """Check that relaxation preserved each specified tetrahedron and E/Z bond."""
    observed = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(observed, replaceExistingTags=True)
    tetrahedral = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    for a, b in zip(mol.GetAtoms(), observed.GetAtoms()):
        if a.GetChiralTag() in tetrahedral and a.GetChiralTag() != b.GetChiralTag():
            return False
    alkene = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)
    for a, b in zip(mol.GetBonds(), observed.GetBonds()):
        if a.GetStereo() in alkene and a.GetStereo() != b.GetStereo():
            return False
    return True


def generate_pose(
    mol: Chem.Mol,
    template: Chem.Mol,
    mappings: Sequence[Sequence[tuple[int, int]]],
    pocket: Pocket,
    *,
    num_confs: int,
    seed: int,
) -> tuple[Chem.Mol, dict]:
    """Sample a total conformer budget across the best alternate core matches."""
    if num_confs < 1:
        raise ValueError("num_confs must be positive")
    if not mappings or any(len(m) < 3 for m in mappings):
        raise ValueError("At least three core atoms are required for pose generation")
    work = Chem.AddHs(mol)
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
    if props is None and not AllChem.UFFHasAllMoleculeParams(work):
        raise ValueError("Missing both MMFF and UFF force-field parameters")
    radii = _radii(mol)
    frame = template.GetConformer().GetPositions()
    best_score, best = (np.inf,), None
    attempted = 0
    n_maps = min(len(mappings), num_confs)
    each, extras = divmod(num_confs, n_maps)
    for rank, mapping in enumerate(mappings[:n_maps]):
        count = each + int(rank < extras)
        try:
            ids, mode = _embed(work, template, mapping, count, (seed + rank) % 2147483647)
        except (RuntimeError, ValueError):
            continue
        left, right = np.asarray(mapping).T
        for cid in ids:
            attempted += 1
            try:
                energy, converged = _relax(work, cid, props, mapping, frame, pocket, radii)
            except (RuntimeError, ValueError):
                continue
            xyz = work.GetConformer(cid).GetPositions()[: len(radii)]
            if not np.isfinite(energy) or not np.isfinite(xyz).all():
                continue
            rmsd = float(np.sqrt(np.square(xyz[left] - frame[right]).sum() / len(left)))
            if rmsd > 1.5:
                continue
            # Copy coordinates into the original graph to preserve atom order,
            # hydrogen counts, aromaticity and stereo flags exactly.
            pose = Chem.Mol(mol)
            pose.RemoveAllConformers()
            conf = Chem.Conformer(len(xyz))
            conf.SetPositions(xyz)
            pose.AddConformer(conf)
            if not _stereo_ok(pose):
                continue
            metrics = assess_pose(pose, pocket)
            # Energies include restraint terms. Only compare within a ligand.
            score = (
                metrics["clashes"],
                not converged,
                energy + 20 * metrics["overlap_sq"] + 0.25 * rank,
            )
            if score < best_score:
                best_score = score
                metrics.update(
                    core_rmsd=rmsd,
                    core_atoms=len(mapping),
                    mapping_rank=rank,
                    force_field="MMFF94s" if props is not None else "UFF",
                    converged=converged,
                    embedding=mode,
                )
                best = pose, metrics
    if best is None:
        raise ValueError("No conformer passed embedding, relaxation, core and stereo checks")
    best[1]["embedded"] = attempted
    return best


def _linked_rings(mol, core):
    """Find isolated phenyl-like rings connected via one non-ring linker."""
    rings = mol.GetRingInfo()
    for ring in rings.AtomRings():
        if not core.isdisjoint(ring) or not all(
            rings.NumAtomRings(i) == 1 and mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring
        ):
            continue
        for offset, i in enumerate(ring):
            for linker in mol.GetAtomWithIdx(i).GetNeighbors():
                if linker.IsInRing() or linker.GetIdx() in core or linker.GetDegree() != 2:
                    continue
                if linker.GetFormalCharge() or any(
                    bond.GetBondType() != Chem.BondType.SINGLE for bond in linker.GetBonds()
                ):
                    continue
                for n in linker.GetNeighbors():
                    if n.GetIdx() in core:
                        yield n.GetIdx(), ring[offset:] + ring[:offset]


def extend_anchor(mol, template, options):
    """Transfer the orientation of a common distal ring across a linker change.

    Only the ring gets extra *pose* restraints. Leave the linker free to relax
    and never use these disjoint anchors as an alchemical correspondence.
    """

    def labels(m, ring):
        return [
            (m.GetAtomWithIdx(i).GetAtomicNum(), m.GetAtomWithIdx(i).GetFormalCharge())
            for i in ring
        ]

    def substituents(m, ring):
        return {
            (k, n.GetAtomicNum())
            for k, i in enumerate(ring)
            for n in m.GetAtomWithIdx(i).GetNeighbors()
            if n.GetIdx() not in ring
        }

    variants = {}
    for rank, option in enumerate(options[:24]):
        matched = dict(option)
        for i, left in _linked_rings(mol, set(matched)):
            for j, ring in _linked_rings(template, set(matched.values())):
                if matched[i] != j:
                    continue
                for right in (ring, ring[:1] + ring[:0:-1]):
                    if labels(mol, left) != labels(template, right):
                        continue
                    extended = tuple(option) + tuple(zip(left, right))
                    overlap = len(substituents(mol, left) & substituents(template, right))
                    variants[extended] = (-len(extended), -overlap, rank)
    return sorted(variants, key=variants.get) if variants else options
