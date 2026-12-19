from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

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
    from fastmapper.atoms import full_molecule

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
