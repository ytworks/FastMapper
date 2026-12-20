import json
from pathlib import Path
from runpy import run_path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

# The benchmark is a repository script outside the installed package.
benchmark = run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "openff.py"))
mcs, prepare, score = (benchmark[name] for name in ("mcs", "prepare", "score"))


def pose(name, smiles="CCO", *, eligible=True, helper=False):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    mol.SetProp("_Name", name)
    mol.SetBoolProp("Eligible", eligible)
    mol.SetBoolProp("Intermediate", helper)
    return mol


def write(path, *molecules):
    with Chem.SDWriter(str(path)) as writer:
        for mol in molecules:
            writer.write(mol)


def test_all_atom_preparation_and_pose_scoring(tmp_path):
    write(
        tmp_path / "ligands.sdf",
        *(pose(i) for i in ("ref", "ok", "bad", "missing", "wrong", "flat")),
    )
    (tmp_path / "protein.pdb").write_text("END\n")
    prepare(tmp_path)
    ref = Chem.SDMolSupplier(str(tmp_path / "reference.sdf"), removeHs=False)[0]
    assert ref.GetNumAtoms() > ref.GetNumHeavyAtoms()
    assert "[H]" not in (tmp_path / "ligands.csv").read_text()
    out = tmp_path / "results"
    out.mkdir()
    ok = pose("ok")
    for atom in ok.GetAtoms():
        if atom.GetAtomicNum() == 1:
            ok.GetConformer().SetAtomPosition(atom.GetIdx(), (10, 5, 3))
    flat = pose("flat")
    AllChem.Compute2DCoords(flat)
    write(out / "poses.sdf", ok, pose("bad", eligible=False), pose("wrong", "CCN"), flat)
    result = score(tmp_path)
    assert result["nonreference"] == 5
    assert result["scored"] == result["under_2_angstrom"] == 1
    assert result["median_angstrom"] == pytest.approx(0)
    assert result["ineligible"] == ["bad"]
    assert result["invalid"] == ["flat"]
    assert result["missing"] == ["missing"]
    assert result["structure_mismatch"] == ["wrong"]


def test_helpers_must_match_report_and_structure(tmp_path):
    write(tmp_path / "ligands.sdf", pose("ref"), pose("other"))
    out = tmp_path / "results"
    out.mkdir()
    write(out / "poses.sdf", pose("other"), pose("mid", "CCC", helper=True))
    with pytest.raises(ValueError, match="intermediate"):
        score(tmp_path)
    report = {
        "intermediates": {"accepted": [{"id": "mid", "smiles": "CCC"}]},
        "ligands": [{"id": "mid", "intermediate": True}],
    }
    (out / "report.json").write_text(json.dumps(report))
    result = score(tmp_path)
    assert result["excluded_intermediates"] == ["mid"]
    assert result["scored"] == result["nonreference"] == 1
    for mol in (pose("mid", "CCN", helper=True), pose("mid", "CCC", helper=False)):
        write(out / "poses.sdf", pose("other"), mol)
        with pytest.raises(ValueError, match="intermediate"):
            score(tmp_path)


def test_original_pose_fixture_without_intermediate_metadata(tmp_path):
    write(tmp_path / "ligands.sdf", pose("ref"), pose("other"))
    out = tmp_path / "results"
    out.mkdir()
    old = Chem.RemoveHs(pose("other"))
    old.ClearProp("Intermediate")
    conf = old.GetConformer()
    conf.SetPositions(conf.GetPositions() + [3.0, 0.0, 0.0])
    write(out / "poses.sdf", old)
    (out / "report.json").write_text(json.dumps({"ligands": [{"id": "other", "eligible": True}]}))
    result = score(tmp_path)
    assert result["median_angstrom"] == pytest.approx(3.0)
    assert result["under_2_angstrom"] == 0


def test_mcs_counts_heavy_atoms_and_retains_imine_stereo(tmp_path, monkeypatch):
    from fastmapper.mcs import Search

    (tmp_path / "ligands.csv").write_text(
        "ID,SMILES\na,[H]/N=C(/C)c1ccccc1\nb,[H]/N=C(\\C)c1ccccc1\n"
    )
    evaluate = Search.evaluate
    sizes = []

    def capture(self, pairs):
        assert all(not mol.GetNumConformers() for mol in self.mols)
        evaluate(self, [*pairs, (0, 0)])
        sizes.append((self.results[0, 0].size, self.results[0, 1].size))

    monkeypatch.setattr(Search, "evaluate", capture)
    mcs(tmp_path, 1)
    # The opposite isomer must lose at least one C=N endpoint. The carbon
    # and its substituents still make a connected eight-heavy-atom fragment.
    assert sizes == [(9, 8), (9, 8)]


def test_mcs_timeout_scope(tmp_path, monkeypatch):
    from fastmapper.mcs import Result, Search

    (tmp_path / "ligands.csv").write_text("ID,SMILES\na,CCC\nb,CCO\nc,CCN\n")

    def fake(self, pairs):
        valid = (((0, 0), (1, 1)),)
        self.results = {
            (0, 1): Result(valid, "unseeded", timeout=True, any_timeout=True),
            (0, 2): Result(valid, "retry_seeded", retried=True, any_timeout=True),
            (1, 2): Result((), "unseeded"),
        }

    monkeypatch.setattr(Search, "evaluate", fake)
    result = mcs(tmp_path, 1)["runs"][0]
    assert result["unseeded"]["timeouts"] == 2
    assert result["adaptive"]["adopted_timeouts"] == 1
    assert result["unseeded_completed"] == result["both_empty"] == 1
