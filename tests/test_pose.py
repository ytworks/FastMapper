import json
import pickle

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper import pose as pose_module
from fastmapper.atoms import full_molecule, heavy_view, identity
from fastmapper.output import _protein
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


def test_zero_occupancy_used_for_cocrystal_identity_only(reference, tmp_path):
    xyz = reference.GetConformer().GetPositions()
    path, exported = tmp_path / "source.pdb", tmp_path / "protein.pdb"
    path.write_text(
        pdb_atom(1, xyz[0] + [5, 0, 0])
        + pdb_atom(2, xyz[0], name=" CB ", occ=0)
        + pdb_atom(3, xyz[0], residue="HOH", name=" O  ", symbol="O", occ=0)
        + "".join(
            pdb_atom(i + 4, pt, residue="LIG", name=f" C{i}", occ=int(i < 3))
            for i, pt in enumerate(xyz)
        )
    )
    pocket = read_pocket(path, reference)
    assert pocket.tree.n == 1
    assert pocket.excluded_residues == ("LIG A   1",)
    with pytest.warns(RuntimeWarning, match="1 zero-occupancy"):
        report = _protein(path, exported, pocket.excluded_residues, pocket.excluded_keys)
    assert not report["unsupported_heterogens"]
    assert report["water_residues_removed"] == ["HOH A   1"]
    pdb = exported.read_text()
    assert " CB " in pdb and "LIG" not in pdb and "HOH" not in pdb


def test_pocket_and_bundle_agree_on_repeated_chain_ids_and_annotations(reference, tmp_path):
    xyz = reference.GetConformer().GetPositions()
    path, exported = tmp_path / "source.pdb", tmp_path / "protein.pdb"
    ligand = "".join(pdb_atom(i, pt, residue="LIG", name=f" C{i}") for i, pt in enumerate(xyz))
    # Both ligand and protein residue labels recur in distinct segments.
    path.write_bytes(
        b"REMARK caf\xe9\n"
        + (
            ligand
            + "TER\n"
            + pdb_atom(10, xyz[0] + 2)
            + "TER\n"
            + pdb_atom(11, xyz[0] + 4)
            + pdb_atom(12, xyz[0] + 5, name=" C1", residue="LIG")
        ).encode()
    )
    pocket = read_pocket(path, reference)
    assert pocket.tree.n == 3
    assert pocket.excluded_residues == ("LIG A   1",)
    report = _protein(path, exported, pocket.excluded_residues, pocket.excluded_keys)
    assert report["unsupported_heterogens"] == ["LIG A   1"]
    lines = exported.read_text().splitlines()
    assert [line[:6].strip() for line in lines] == ["ATOM", "TER", "ATOM", "HETATM", "END"]
    np.testing.assert_array_equal(read_pocket(exported, reference).tree.data, pocket.tree.data)


def test_md_water_and_heterogen_hydrogens_without_element(reference, tmp_path):
    path = tmp_path / "receptor.pdb"
    xyz = reference.GetConformer().GetPositions()[0]
    waters = ("SOL", "SPC", "T3P", "T4P", "OPC")
    path.write_text(
        "".join(
            pdb_atom(i, xyz, residue=residue, name=" OW ", symbol="O")
            for i, residue in enumerate(waters, 1)
        )
        + "".join(
            pdb_atom(i, xyz, residue="LIG", name=hydrogen, symbol="")
            for i, hydrogen in enumerate(("HO1", "HG1", "HE2"), 6)
        )
        + pdb_atom(9, xyz + 3, residue="HG ", name="HG", symbol="")
        + pdb_atom(10, xyz + 4, residue="LIG", name="HG2", symbol="Hg")
        + pdb_atom(11, xyz + 2, residue="EMC", name="HG", symbol="")
        + pdb_atom(12, xyz + 2, residue="MBO", name="HG", symbol="")
        + pdb_atom(13, xyz + 2, residue="MBO", name=" HG ", symbol="H")
    )
    pocket = read_pocket(path, reference)
    assert pocket.tree.n == 4
    assert all(r == Chem.GetPeriodicTable().GetRvdw(80) for r in pocket.radii)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    ("first", "opposite"),
    [
        ("F/C=C/Cl", r"F/C=C\Cl"),
        ("[H]/N=C(/C)c1ccccc1", r"[H]/N=C(\C)c1ccccc1"),
    ],
)
def test_stereo_check_rejects_inverted_alkene_and_imine(legacy, first, opposite):
    original = Chem.GetUseLegacyStereoPerception()
    try:
        Chem.SetUseLegacyStereoPerception(legacy)
        a, b = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in (first, opposite)]
        assert AllChem.EmbedMolecule(b, randomSeed=101) == 0
        a.AddConformer(b.GetConformer())
        assert pose_module._stereo_ok(b)
        assert not pose_module._stereo_ok(a)
    finally:
        Chem.SetUseLegacyStereoPerception(original)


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


@pytest.mark.parametrize("smiles", ["[H]/N=C(/C)c1ccccc1", "[2H]Cc1ccccc1"])
def test_pose_retains_relaxed_hydrogens(reference, tmp_path, monkeypatch, smiles):
    path = tmp_path / "receptor.pdb"
    path.write_text(pdb_atom(1, reference.GetConformer().GetPositions()[0] + [0, 0, 5]))
    pocket = read_pocket(path, reference)
    mol = heavy_view(Chem.MolFromSmiles(smiles))
    hit = mol.GetSubstructMatch(Chem.MolFromSmiles("c1ccccc1"))
    maps = [tuple(zip(hit, range(1, 7)))]
    relaxed = []
    original = pose_module._relax

    def capture(work, cid, *args):
        result = original(work, cid, *args)
        relaxed.append(work.GetConformer(cid).GetPositions())
        return result

    monkeypatch.setattr(pose_module, "_relax", capture)
    pose, _ = generate_pose(mol, reference, maps, pocket, num_confs=1, seed=141)
    assert identity(mol) == identity(pose)
    full = full_molecule(pose)
    assert full.GetNumAtoms() > pose.GetNumAtoms() == mol.GetNumAtoms()
    np.testing.assert_allclose(full.GetConformer().GetPositions(), relaxed[0])
    assert pose_module._stereo_ok(full)


def test_bis_cf3_ring_flip_survives_leaf_permutations(tmp_path):
    reference = Chem.AddHs(Chem.MolFromSmiles("NC(=O)c1cc(C(F)(F)F)cc(C(F)(F)F)c1"))
    assert AllChem.EmbedMolecule(reference, randomSeed=903) == 0
    AllChem.MMFFOptimizeMolecule(reference)
    reference = Chem.RemoveHs(reference)
    mol = Chem.MolFromSmiles("NC(=O)c1c(Cl)c(C(F)(F)F)cc(C(F)(F)F)c1")
    hits = mol.GetSubstructMatches(reference, uniquify=False)
    assert len(hits) == 72  # two ring orientations, each with (3!)² terminal permutations
    maps = [tuple(zip(hit, range(len(hit)))) for hit in sorted(hits)]
    xyz = reference.GetConformer().GetPositions()
    ring = reference.GetRingInfo().AtomRings()[0]
    direction = xyz[4] - xyz[list(ring)].mean(axis=0)
    path = tmp_path / "receptor.pdb"
    path.write_text(pdb_atom(1, xyz[4] + direction * 2.1))
    pocket = read_pocket(path, reference)
    opts = {"num_confs": 2, "seed": 342}
    first, initial = generate_pose(mol, reference, maps, pocket, **opts)
    assert initial["clashes"] == 0
    assert initial["embedded"] == 2
    reverse, _ = generate_pose(mol, reference, maps[::-1], pocket, **opts)
    np.testing.assert_allclose(
        first.GetConformer().GetPositions(), reverse.GetConformer().GetPositions(), atol=1e-6
    )
    candidates = pose_module.generate_poses(mol, reference, maps, pocket, **opts)
    assert len(candidates) == 2
    assert candidates[0][1]["pose_penalty"] == 0
    assert candidates[1][1]["clashes"] > 0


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
