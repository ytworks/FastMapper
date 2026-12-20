from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper.atoms import full_molecule, identity
from fastmapper.fep import _matches_ligand
from fastmapper.inputs import read_series


@pytest.mark.parametrize(
    "smi,other",
    [
        ("[H]/N=C(/C)c1ccccc1", "[H]/N=C(\\C)c1ccccc1"),
        ("[2H][C@H](Cl)F", "[2H][C@@H](Cl)F"),
        ("[2H]CCC", "CCC"),
    ],
)
def test_preserve_hydrogen_stereo_and_isotope(tmp_path: Path, smi, other):
    ref = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert AllChem.EmbedMolecule(ref, randomSeed=18) == 0
    with Chem.SDWriter(str(tmp_path / "ref.sdf")) as writer:
        writer.write(ref)
    csv = tmp_path / "smiles.csv"
    csv.write_text(f"A,{smi}\nB,{other}\n")
    series = read_series(csv, tmp_path / "ref.sdf")
    assert series.ref == 0 and not series.aliases
    a, b = map(full_molecule, series.mols)
    assert Chem.MolToSmiles(a) == Chem.MolToSmiles(ref) != Chem.MolToSmiles(b)
    order = sorted(
        range(ref.GetNumAtoms()), key=lambda i: ref.GetAtomWithIdx(i).GetAtomicNum() == 1
    )
    assert np.allclose(
        a.GetConformer().GetPositions(), ref.GetConformer().GetPositions()[order], atol=1e-4
    )
    with pytest.raises(ValueError, match="unique match"):
        read_series(csv, tmp_path / "ref.sdf", "B")
    assert not _matches_ligand(a, {"undefined_stereo": True, "smiles": other})


def test_reference_and_provisional_matching_skip_ordinary_h_permutations(tmp_path, monkeypatch):
    ref = Chem.AddHs(Chem.MolFromSmiles("CC(C)(C)N[C@H](F)CC"))
    assert AllChem.EmbedMolecule(ref, randomSeed=2) == 0
    with Chem.SDWriter(str(tmp_path / "ref.sdf")) as writer:
        writer.write(ref)
    csv = tmp_path / "smiles.csv"
    other = "CC(C)(C)N[C@@H](F)CC"
    csv.write_text(f"open,CC(C)(C)NC(F)CC\nopposite,{other}\n")

    # Guard the search space directly, without timing a deliberately slow mismatch.
    original = Chem.Mol.HasSubstructMatch

    def compact(actual, query, **kwargs):
        assert all(m.GetNumAtoms() == m.GetNumHeavyAtoms() for m in (actual, query))
        return original(actual, query, **kwargs)

    monkeypatch.setattr(Chem.Mol, "HasSubstructMatch", compact)
    series = read_series(csv, tmp_path / "ref.sdf")
    assert series.ref == 0 and full_molecule(series.mols[0]).GetNumAtoms() == ref.GetNumAtoms()
    assert not _matches_ligand(ref, {"undefined_stereo": True, "smiles": other})
    with pytest.raises(ValueError, match="unique match"):
        read_series(csv, tmp_path / "ref.sdf", "opposite")


def test_mixed_isotope_double_bond_never_aliases_requested_isomers(tmp_path):
    ref = Chem.AddHs(Chem.MolFromSmiles("CCC"))
    assert AllChem.EmbedMolecule(ref, randomSeed=18) == 0
    sdf = tmp_path / "ref.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(ref)
    csv = tmp_path / "input.csv"
    csv.write_text("R,CCC\nE,[2H]/C=C/CC\nZ,[2H]/C=C\\CC\n")
    parsed = Chem.MolFromSmiles("[2H]/C=C/CC")
    if parsed.GetBondWithIdx(1).GetStereo() == Chem.BondStereo.STEREONONE:
        with pytest.raises(ValueError, match=r"CSV line 2 \(E\).*isotope.*E/Z"):
            read_series(csv, sdf)
    else:
        series = read_series(csv, sdf)
        assert not series.aliases and identity(series.mols[1]) != identity(series.mols[2])
    # The directions belong to a different double bond.
    csv.write_text("R,CCC\nopen,[2H]C=CC/C=C/C\n")
    assert read_series(csv, sdf).ids == ["R", "open"]


@pytest.mark.parametrize(
    "smi,opposite",
    [
        ("NC(=O)/C=C/c1ccccc1", "NC(=O)/C=C\\c1ccccc1"),
        ("NC(=O)/C=C\\c1ccccc1", "NC(=O)/C=C/c1ccccc1"),
        ("[H]/N=C(/N)c1ccccc1", "[H]/N=C(\\N)c1ccccc1"),
    ],
)
def test_reference_recovers_either_from_original_coordinates(tmp_path, smi, opposite):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert AllChem.EmbedMolecule(mol, randomSeed=18) == 0
    if smi.startswith("NC"):
        mol = Chem.RemoveHs(mol)
    expected = identity(mol)
    Chem.RemoveStereochemistry(mol)
    sdf = tmp_path / "ref.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(mol)
    csv = tmp_path / "input.csv"
    csv.write_text(f"R,{smi}\nother,{opposite}\n")
    series = read_series(csv, sdf)
    assert series.ref == 0 and not series.undefined
    assert identity(series.mols[0]) == expected
    assert len(series.stereo_notes[0]["stereo_from_3d"]) == 1
    with pytest.raises(ValueError, match="unique match"):
        read_series(csv, sdf, "other")
    csv.write_text(f"R,{identity(mol)}\nother,CCC\n")
    assert not read_series(csv, sdf).undefined


@pytest.mark.parametrize("missing_h", [True, False])
def test_reference_no_either_recovery_without_decisive_input_geometry(tmp_path, missing_h):
    if missing_h:
        ref = Chem.MolFromSmiles("N=C(N)c1ccccc1")
        assert AllChem.EmbedMolecule(ref, randomSeed=12) == 0
    else:
        ref = Chem.MolFromSmiles("FC=CCl")
        conf = Chem.Conformer(4)
        for i, xyz in enumerate([(-1, 1, 0), (0, 0, 0), (1.3, 0, 0), (2, 0, 1)]):
            conf.SetAtomPosition(i, xyz)
        ref.AddConformer(conf)
    sdf = tmp_path / "ref.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(ref)
    csv = tmp_path / "input.csv"
    csv.write_text(f"R,{Chem.MolToSmiles(ref)}\nother,CCC\n")
    series = read_series(csv, sdf)
    assert series.undefined == {0}
    assert "stereo_from_3d" not in series.stereo_notes[0]
    assert "bond" in series.stereo_notes[0]["undefined_stereo_sites"][0]


def test_charged_hydrogen_changes_projected_charge():
    from fastmapper.inputs import _validate

    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    mol = Chem.MolFromSmiles("[H-]C(C)C", parser)
    with pytest.raises(ValueError, match="hydrogen"):
        _validate(mol, "ligand")


def test_engine_aromaticity_comparison_keeps_p38_pyridone_bonds():
    from fastmapper.engines import cufep, openfe

    original = Chem.AddHs(Chem.MolFromSmiles("Cn1c(=O)ccc2cnc(N)nc21"))
    assert AllChem.EmbedMolecule(original, randomSeed=18) == 0
    mdl = Chem.Mol(original)
    Chem.Kekulize(mdl, clearAromaticFlags=True)
    Chem.SetAromaticity(mdl, Chem.AromaticityModel.AROMATICITY_MDL)
    assert Chem.MolToSmiles(original) != Chem.MolToSmiles(mdl)
    for check in (cufep._validate_ligand, openfe._verify_ligand):
        check(original, mdl)
        other = Chem.Mol(mdl)
        other.GetAtomWithIdx(0).SetIsotope(13)
        with pytest.raises(ValueError):
            check(original, other)
    assert Chem.MolToSmiles(original) != Chem.MolToSmiles(mdl)


def test_engine_reports_missing_relative_ring_stereo_even_with_identical_coordinates():
    from fastmapper.engines import cufep, openfe

    original = Chem.AddHs(Chem.MolFromSmiles("N[C@H]1CC[C@H](O)CC1"))
    assert AllChem.EmbedMolecule(original, randomSeed=101) == 0
    restored = Chem.Mol(original)
    Chem.RemoveStereochemistry(restored)
    for check in (cufep._validate_ligand, openfe._verify_ligand):
        with pytest.raises(ValueError, match="stereochemistry"):
            check(original, restored)
