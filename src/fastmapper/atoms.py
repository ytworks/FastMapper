"""Full ligand identity and a compact heavy-atom view for topology searches."""

import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment


def explicit(mol):
    """Keep the relative order of heavy atoms and of all supplied hydrogens."""
    full = Chem.AddHs(mol, addCoords=bool(mol.GetNumConformers()))
    order = sorted(
        range(full.GetNumAtoms()), key=lambda i: full.GetAtomWithIdx(i).GetAtomicNum() == 1
    )
    if order != list(range(len(order))):
        full = Chem.RenumberAtoms(full, order)
    return full


def heavy_view(mol):
    """Project the graph without losing hydrogen-defined stereo or isotope labels.

    The paired objects live only in memory. Make a fresh projection after changing
    connectivity or coordinates. Never read the companion graph from an SDF tag.
    """
    full = explicit(mol)
    heavy = Chem.RemoveAllHs(full)
    heavy._full_ligand = full
    return heavy


def full_molecule(mol):
    if not hasattr(mol, "_full_ligand"):
        return explicit(mol)
    full = Chem.Mol(mol._full_ligand)
    if mol.HasProp("_Name"):
        full.SetProp("_Name", mol.GetProp("_Name"))
    return full


def identity(mol):
    """Compact isomeric SMILES, retaining D and stereo-defining hydrogen atoms."""
    return Chem.MolToSmiles(Chem.RemoveHs(full_molecule(mol)))


def matches_declaration(actual, declared):
    """Check full graphs, allowing only stereo left open by the declaration."""
    if actual.GetNumAtoms() != declared.GetNumAtoms():
        return False

    def topology(mol):
        # A substructure query alone can match an unlabeled atom to an isotope.
        graph = Chem.Mol(mol)
        Chem.RemoveStereochemistry(graph)
        return Chem.MolToSmiles(graph)

    # Avoid enumerating permutations of equivalent H on a stereo mismatch.
    # Keep isotope labels and H defining double-bond geometry on these copies.
    return topology(actual) == topology(declared) and Chem.RemoveHs(actual).HasSubstructMatch(
        Chem.RemoveHs(declared), useChirality=True
    )


def _hydrogens(mol, idx):
    groups = {}
    for a in mol.GetAtomWithIdx(idx).GetNeighbors():
        if a.GetAtomicNum() == 1:
            groups.setdefault((a.GetIsotope(), a.GetFormalCharge()), []).append(a.GetIdx())
    return groups


def all_atom_map(a, b, heavy_map):
    """One-to-one local H assignment in the fixed frame, without moving atoms.

    Bond constraints are force-field specific and are checked again during setup.
    """
    xyz_a, xyz_b = (m.GetConformer().GetPositions() for m in (a, b))
    pairs = list(heavy_map)
    for i, j in heavy_map:
        left, right = _hydrogens(a, i), _hydrogens(b, j)
        for key in sorted(left.keys() & right.keys()):
            u, v = left[key], right[key]
            delta = xyz_a[u, None] - xyz_b[v]
            rows, cols = linear_sum_assignment(np.square(delta).sum(axis=2))
            pairs.extend((u[k], v[l]) for k, l in zip(rows, cols))
    return sorted(pairs)


def partition(a, b, mapping):
    """JSON mapping v2. Both index sets refer directly to the written SDF."""
    complete = all_atom_map(a, b, mapping)
    result = {"atom_pairs": mapping, "all_atom_pairs": complete}
    for k, (name, mol) in enumerate((("a", a), ("b", b))):
        result[f"unmapped_{name}"] = sorted(
            set(range(mol.GetNumHeavyAtoms())) - {p[k] for p in mapping}
        )
        result[f"all_unmapped_{name}"] = sorted(
            set(range(mol.GetNumAtoms())) - {p[k] for p in complete}
        )
    return result


def indexed_identity(mol):
    """Compare atom-by-atom connectivity using one aromaticity model on copies.

    OpenFF can express a pyridone ring in Kekulé form where the SDF reader
    assigned aromatic bonds. Preserve the actual input and engine graphs.
    """
    copy = Chem.Mol(mol)
    Chem.SanitizeMol(copy)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(copy)


def validate_roundtrip(original, restored, *, engine, atol):
    """Reject changes in atom identity, stereochemistry or the receptor frame."""

    def labels(mol):
        return [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge()) for a in mol.GetAtoms()]

    if labels(original) != labels(restored):
        raise ValueError(f"{engine} changed ligand atom identities or atom order")
    if indexed_identity(original) != indexed_identity(restored):
        # Distinguish loss of a stereo tag from changed bonds without mutating
        # either input. The two cases are both ineligible.
        a, b = Chem.Mol(original), Chem.Mol(restored)
        Chem.RemoveStereochemistry(a)
        Chem.RemoveStereochemistry(b)
        if indexed_identity(a) == indexed_identity(b):
            raise ValueError(f"{engine} changed or discarded ligand stereochemistry")
        raise ValueError(f"{engine} changed ligand connectivity or atom order")
    if not np.allclose(
        original.GetConformer().GetPositions(),
        restored.GetConformer().GetPositions(),
        atol=atol,
        rtol=0,
    ):
        raise ValueError(f"{engine} changed ligand coordinates or atom order")
