import json
import pickle

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper.pose import assess_pose, generate_pose, read_pocket


@pytest.fixture
def reference():
    mol = Chem.AddHs(Chem.MolFromSmiles("Cc1ccccc1"))
    assert AllChem.EmbedMolecule(mol, randomSeed=25) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()
    conf.SetPositions(conf.GetPositions() + np.array([30.0, -12.0, 50.0]))
    return mol


def pdb_atom(n, xyz, *, residue="GLY", name=" CA ", alt=" ", occ=1, symbol="C"):
    record = "ATOM" if residue == "GLY" else "HETATM"
    x, y, z = xyz
    return (
        f"{record:<6}{n:5} {name:4}{alt}{residue} A   1    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}  0.00          {symbol:>2}\n"
    )


def test_pocket_filters_cocrystal_water_hydrogen_altloc_and_models(reference, tmp_path):
    xyz = reference.GetConformer().GetPositions()
    path = tmp_path / "complex.pdb"
    path.write_text(
        "MODEL        1\n"
        + pdb_atom(1, xyz[0], alt="A", occ=0.3)
        + pdb_atom(2, xyz[0] + [5, 0, 0], alt="B", occ=0.7, symbol="")
        + pdb_atom(3, xyz[0], name=" H  ", symbol="H")
        + pdb_atom(4, xyz[0], residue="HOH", name=" O  ", symbol="O")
        + pdb_atom(5, xyz[0], residue="ZN ", name="ZN  ", symbol="Zn")
        + "".join(pdb_atom(i + 6, pt, residue="LIG", name=f" C{i}") for i, pt in enumerate(xyz))
        + "ENDMDL\nMODEL        2\n"
        + pdb_atom(20, xyz[1])
        + "ENDMDL\n"
    )
    pocket = pickle.loads(pickle.dumps(read_pocket(path, reference)))
    assert pocket.tree.n == 2
    np.testing.assert_allclose(pocket.tree.data[0], xyz[0] + [5, 0, 0], atol=0.001)
    assert pocket.excluded_residues == ("LIG A   1",)
    assert assess_pose(reference, pocket)["clashes"] >= 1


def test_pocket_must_surround_reference(reference, tmp_path):
    path = tmp_path / "receptor.pdb"
    path.write_text(pdb_atom(1, [0, 0, 0]))
    with pytest.raises(ValueError, match="coordinate frames"):
        read_pocket(path, reference)
    path.write_text("END\n")
    with pytest.raises(ValueError, match="no usable"):
        read_pocket(path, reference)
    path.write_text(pdb_atom(1, [np.nan, 1, 1]))
    with pytest.raises(ValueError, match="line 1"):
        read_pocket(path, reference)


@pytest.mark.parametrize(
    ("smiles", "field"),
    [
        ("N[C@@H](C(=O)O)Cc1ccccc1", "MMFF94s"),
        ("F/C=C/Cc1ccccc1", "MMFF94s"),
        ("B(O)(O)Cc1ccccc1", "UFF"),
    ],
)
def test_pose_preserves_frame_indices_stereo_and_seed(reference, tmp_path, smiles, field):
    path = tmp_path / "receptor.pdb"
    xyz = reference.GetConformer().GetPositions()
    path.write_text(pdb_atom(1, xyz[0] + [0, 0, 5]))
    pocket = read_pocket(path, reference)
    mol = Chem.MolFromSmiles(smiles)
    matches = mol.GetSubstructMatches(Chem.MolFromSmarts("Cc1ccccc1"), uniquify=False)
    maps = [list(zip(match, range(len(match)))) for match in matches]

    pose, info = generate_pose(mol, reference, maps, pocket, num_confs=4, seed=123)
    assert mol.GetNumConformers() == 0
    assert pose.GetNumConformers() == 1 and pose.GetConformer().Is3D()
    assert info["force_field"] == field and info["core_rmsd"] < 0.25
    assert info["clashes"] == 0
    assert info["embedded"] == 4
    json.dumps(info, allow_nan=False)
    coords = pose.GetConformer().GetPositions()
    chosen = matches[info["mapping_rank"]]
    np.testing.assert_allclose(coords[list(chosen)], xyz, atol=0.25)
    Chem.AssignStereochemistryFrom3D(pose)
    assert Chem.MolToSmiles(pose) == Chem.MolToSmiles(mol)
    other, _ = generate_pose(mol, reference, maps, pocket, num_confs=4, seed=123)
    np.testing.assert_allclose(coords, other.GetConformer().GetPositions())


def test_alternate_mapping_avoids_obstacle(reference, tmp_path):
    # The first alignment places chlorine along the methyl direction, directly
    # into a receptor atom. A ring rotation lets it occupy the open side.
    xyz = reference.GetConformer().GetPositions()
    path = tmp_path / "receptor.pdb"
    path.write_text(pdb_atom(1, xyz[0] + 0.95 * (xyz[0] - xyz[1])))
    pocket = read_pocket(path, reference)
    mol = Chem.MolFromSmiles("Clc1ccccc1")
    ring = list(range(1, 7))
    maps = [list(zip(ring, ring)), list(zip(ring, ring[3:] + ring[:3]))]
    _, initial = generate_pose(mol, reference, maps[:1], pocket, num_confs=1, seed=602)
    assert initial["clashes"] > 0
    _, improved = generate_pose(mol, reference, maps, pocket, num_confs=2, seed=602)
    assert improved["clashes"] == 0
    assert improved["mapping_rank"] == 1


def test_fallback_restores_frame_after_constrained_embedding_failure(
    reference, tmp_path, monkeypatch
):
    path = tmp_path / "receptor.pdb"
    path.write_text(pdb_atom(1, reference.GetConformer().GetPositions()[0] + [0, 0, 5]))
    pocket = read_pocket(path, reference)
    embed = AllChem.EmbedMultipleConfs

    def fail_on_anchors(mol, count, params):
        if params.useRandomCoords:
            raise RuntimeError("Inconsistent bounds")
        return embed(mol, count, params)

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", fail_on_anchors)
    mol = Chem.MolFromSmiles("CCc1ccccc1")
    maps = [tuple((i + 1, i) for i in range(7))]
    _, info = generate_pose(mol, reference, maps, pocket, num_confs=2, seed=123)
    assert info["embedding"] == "aligned"
    assert info["core_rmsd"] < 0.25
    with pytest.raises(ValueError, match="three core atoms"):
        generate_pose(mol, reference, [], pocket, num_confs=2, seed=123)
