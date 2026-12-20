import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper.cli import main
from fastmapper.fep import load_bundle
from fastmapper.inputs import read_series
from fastmapper.mcs import Graph
from fastmapper.planner import Settings, _geometry, _intact_rings
from fastmapper.pose import extend_anchor


@pytest.fixture
def inputs(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("O=C(N)c1ccccc1"))
    assert AllChem.EmbedMolecule(mol, randomSeed=12) == 0
    # Noncanonical atom order and a pose far from the origin.
    conf = mol.GetConformer()
    conf.SetPositions(conf.GetPositions() + [11, 23, -8])
    with Chem.SDWriter(str(tmp_path / "ref.sdf")) as w:
        w.write(mol)
    (tmp_path / "input.csv").write_text(
        "\ufeffID,SMILES,unused\nA,NC(=O)c1ccc(F)cc1,x\n"
        "R,NC(=O)c1ccccc1,x\nB,NC(=O)c1ccc(Cl)cc1,x\n"
        "C,NC(=O)c1ccc(C)cc1,x\nR-alias,O=C(N)c1ccccc1,x\n",
        encoding="utf-8",
    )
    (tmp_path / "pocket.pdb").write_text(
        "ATOM      1  CA  ALA A   1      11.000  23.000  -2.000  1.00  0.00           C  \nEND\n"
    )
    return [
        "--csv",
        str(tmp_path / "input.csv"),
        "--reference",
        str(tmp_path / "ref.sdf"),
        "--pdb",
        str(tmp_path / "pocket.pdb"),
        "--out",
        str(tmp_path / "results"),
        "--conformers",
        "2",
        "--workers",
        "2",
    ]


def test_cli_end_to_end(inputs, tmp_path):
    out = tmp_path / "results"
    out.mkdir()
    assert main(inputs) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["reference"] == "R" and report["aliases"] == {"R-alias": "R"}
    assert report["connected"] and report["stats"]["cycles"] == 1
    assert report["stats"]["unique_pairs"] == 6
    assert len(report["cycle_checks"]) == 1
    assert report["cycle_checks"][0]["retained_atoms"] >= 5
    assert not report["cycle_checks"][0]["mismatches"]
    graph = nx.read_graphml(out / "network.graphml")
    assert graph.number_of_edges() == 4
    assert {d["ligand_id"] for _, d in graph.nodes(data=True)} == set("ARBC")
    poses = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(out / "poses.sdf"))}
    assert set(poses) == set("ARBC")
    ref = next(iter(Chem.SDMolSupplier(str(tmp_path / "ref.sdf"))))
    assert np.array_equal(
        ref.GetConformer().GetPositions(), poses["R"].GetConformer().GetPositions()
    )
    with (out / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    for row in rows:
        a, b = Chem.SDMolSupplier(str(out / row["sdf"]))
        info = json.loads((out / row["json"]).read_text())
        assert info["index_base"] == 0 and info["formal_charge"] == 0
        for key, mol in [("id_a", a), ("id_b", b)]:
            assert row[key] == mol.GetProp("_Name") == info[key]
            assert np.array_equal(
                mol.GetConformer().GetPositions(), poses[row[key]].GetConformer().GetPositions()
            )
        left, right = zip(*info["atom_pairs"])
        for suffix, indices, mol in [("a", left, a), ("b", right, b)]:
            assert sorted(list(indices) + info[f"unmapped_{suffix}"]) == list(
                range(mol.GetNumAtoms())
            )
        assert all(
            a.GetAtomWithIdx(i).GetAtomicNum() == b.GetAtomWithIdx(j).GetAtomicNum()
            for i, j in info["atom_pairs"]
        )
        d = (
            a.GetConformer().GetPositions()[list(left)]
            - b.GetConformer().GetPositions()[list(right)]
        )
        assert np.sqrt(np.square(d).sum() / len(left)) == pytest.approx(info["rmsd"], abs=0.0002)
    # Protect existing results.
    assert main(inputs) == 2
    assert report == json.loads((out / "report.json").read_text())


@pytest.mark.parametrize("flags,expected", [(["--tree-only"], 3), (["--budget", "5"], 5)])
def test_count_controls(inputs, tmp_path, flags, expected):
    assert main(inputs + flags) == 0
    report = json.loads((tmp_path / "results/report.json").read_text())
    assert report["stats"]["selected"] == expected


def test_too_small_budget(inputs, tmp_path):
    assert main(inputs + ["--budget", "2"]) == 2
    assert not (tmp_path / "results").exists()


def test_partial_network(inputs, tmp_path):
    with (tmp_path / "input.csv").open("a") as f:
        f.write("ion,[NH3+]Cc1ccccc1\nunknown,CC(O)c1ccccc1\nno_anchor,CCC\n")
    assert main(inputs) == 3
    report = json.loads((tmp_path / "results/report.json").read_text())
    assert set(report["isolates"]) == {"ion", "unknown", "no_anchor"}
    info = {x["id"]: x for x in report["ligands"]}
    assert info["unknown"]["undefined_stereo"]
    assert not info["unknown"]["eligible"] and not info["no_anchor"]["has_pose"]
    assert info["ion"]["charge"] == 1
    assert all(
        "ion" not in line for line in (tmp_path / "results/pairs.csv").read_text().splitlines()[1:]
    )


def test_stereo_diagnostics_name_ligand_and_atom_or_bond(inputs, tmp_path, capsys):
    with (tmp_path / "input.csv").open("a") as stream:
        stream.write("amine,C[NH+](CC)CCc1ccccc1\namidine,NC(=N)c1ccccc1\n")
    assert main(inputs) == 3
    warnings = capsys.readouterr().err
    report = json.loads((tmp_path / "results/report.json").read_text())
    info = {x["id"]: x for x in report["ligands"]}
    for name, site in [("amine", "atom N["), ("amidine", "bond ")]:
        assert not info[name]["eligible"]
        (detail,) = info[name]["undefined_stereo_sites"]
        assert detail.startswith(site) and detail in warnings and name in warnings


def test_reference_stereo_recovery_reports_bond(inputs, tmp_path, capsys):
    ref = Chem.AddHs(Chem.MolFromSmiles("NC(=O)/C=C/c1ccccc1"))
    assert AllChem.EmbedMolecule(ref, randomSeed=12) == 0
    ref.GetConformer().SetPositions(ref.GetConformer().GetPositions() + [11, 23, -8])
    Chem.RemoveStereochemistry(ref)
    with Chem.SDWriter(str(tmp_path / "ref.sdf")) as writer:
        writer.write(ref)
    (tmp_path / "input.csv").write_text("R,NC(=O)C=Cc1ccccc1\nA,NC(=O)/C=C/c1ccc(F)cc1\n")
    assert main(inputs) == 0
    warnings = capsys.readouterr().err
    report = json.loads((tmp_path / "results/report.json").read_text())
    (site,) = report["ligands"][0]["stereo_from_3d"]
    assert site == "bond C[3]=C[4]" and site in warnings and "3D" in warnings
    data, _ = load_bundle(tmp_path / "results")
    assert data["ligands"]["L00001"]["smiles"] == "NC(=O)/C=C/c1ccccc1"


def test_no_header_and_reference_id(inputs):
    path, ref = Path(inputs[1]), Path(inputs[3])
    path.write_text("A,NC(=O)c1ccc(F)cc1\nR,NC(=O)c1ccccc1\n")
    assert read_series(path, ref, "R").ref == 1
    with pytest.raises(ValueError, match="unique match"):
        read_series(path, ref, "A")
    with pytest.raises(ValueError, match="Unknown"):
        read_series(path, ref, "missing")


@pytest.mark.parametrize("line", ["R,CCC", "Z,CCC.Cl", "X,bad", "Y,", "Z,CCC garbage", "other"])
def test_invalid_input(inputs, tmp_path, line):
    with (tmp_path / "input.csv").open("a") as f:
        f.write(line + "\n")
    assert main(inputs) == 2 and not (tmp_path / "results").exists()


def test_two_dimensional_reference(inputs, tmp_path):
    ref = Chem.MolFromSmiles("NC(=O)c1ccccc1")
    AllChem.Compute2DCoords(ref)
    with Chem.SDWriter(str(tmp_path / "flat.sdf")) as writer:
        writer.write(ref)
    with pytest.raises(ValueError, match="3D"):
        read_series(tmp_path / "input.csv", tmp_path / "flat.sdf")


def test_symmetry_and_no_fitting():
    a = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    b = a[::-1]
    opts = [[(0, 0), (1, 1), (2, 2)], [(0, 2), (1, 1), (2, 0)]]
    assert _geometry(opts, a, b, Settings()) == (opts[1], 0, 0, False)
    assert _geometry(opts, a, b + 3, Settings())[-1]


def test_fused_ring_cut_is_not_eligible():
    mol = Chem.MolFromSmiles("c1ccc2c(c1)CCC2")
    assert not _intact_rings(Graph(mol), set(range(6)))
    assert _intact_rings(Graph(mol), set(range(9)))


def test_distal_anchor_preserves_ring_across_linker_change():
    a, b = map(Chem.MolFromSmiles, ["c1ccccc1Oc2ccccc2", "c1ccccc1Sc2ccccc2"])
    core = tuple((i, i) for i in range(6))
    options = extend_anchor(a, b, [core])
    assert len(options) == 2 and all(len(m) == 12 for m in options)
    assert all(i != 6 and j != 6 for m in options for i, j in m)


def test_cycle_check_reports_atom_permutation():
    from fastmapper.output import _cycle_checks

    graph = nx.cycle_graph(3)
    rows = {
        (0, 1): {"mapping": [(0, 0), (1, 1)]},
        (1, 2): {"mapping": [(0, 0), (1, 1)]},
        (0, 2): {"mapping": [(0, 1), (1, 0)]},
    }
    (result,) = _cycle_checks(graph, ["a", "b", "c"], rows)
    assert result["retained_atoms"] == 2
    assert sorted(result["mismatches"]) == [[0, 1], [1, 0]]


def test_failed_minimization_is_excluded(inputs, tmp_path, monkeypatch):
    from fastmapper import planner

    real = planner.generate_poses

    def failed(*args, **kwargs):
        return [(pose, dict(info, converged=False)) for pose, info in real(*args, **kwargs)]

    monkeypatch.setattr(planner, "generate_poses", failed)
    assert main(inputs) == 3
    report = json.loads((tmp_path / "results/report.json").read_text())
    assert report["stats"]["selected"] == 0 and len(report["isolates"]) == 4
    assert all(
        x.get("reason") == "minimization_failed" for x in report["ligands"] if x["id"] != "R"
    )


@pytest.mark.parametrize("flag", ["--conformers", "--timeout", "--rounds"])
def test_excessive_numeric_input(inputs, flag, capsys):
    assert main(inputs + [flag, str(2**65)]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_destination_modes_and_preflight(inputs, tmp_path, monkeypatch):
    import os
    import stat

    out = Path(inputs[7])
    old = os.umask(0o002)
    try:
        assert main(inputs) == 0
        assert stat.S_IMODE(out.stat().st_mode) == 0o775
        shared = tmp_path / "shared"
        shared.mkdir()
        shared.chmod(0o2775)
        # Some macOS volumes ignore setgid even when explicitly requested.
        mode = stat.S_IMODE(shared.stat().st_mode)
        assert main(inputs[:7] + [str(shared)] + inputs[8:]) == 0
        assert stat.S_IMODE(shared.stat().st_mode) == mode
    finally:
        os.umask(old)

    def unexpected(*args):
        pytest.fail("calculated before validating destination")

    monkeypatch.setattr("fastmapper.cli.plan", unexpected)
    empty = tmp_path / "empty"
    empty.mkdir()
    link = tmp_path / "link"
    link.symlink_to(empty)
    monkeypatch.chdir(empty)
    for path in (".", str(link)):
        assert main(inputs[:7] + [path] + inputs[8:]) == 2
    assert link.is_symlink() and not list(empty.iterdir())


def test_smiles_traversal_preserves_bis_cf3_network(inputs, tmp_path):
    # A symmetric 3,5-bis(CF3) reference leaves two ways to place the tert-butyl.
    # Three ligands sharing that substitution must agree on the orientation.
    ref = "NC(=O)c1cc(C(F)(F)F)cc(C(F)(F)F)c1"
    smiles = [ref] + [prefix + "NC(=O)c1cc(C(F)(F)F)cc(C(C)(C)C)c1" for prefix in ("", "C", "CC")]
    mol = Chem.AddHs(Chem.MolFromSmiles(ref))
    assert AllChem.EmbedMolecule(mol, randomSeed=77) == 0
    with Chem.SDWriter(str(tmp_path / "ref.sdf")) as writer:
        writer.write(mol)
    xyz = mol.GetConformer().GetPositions()[: mol.GetNumHeavyAtoms()]
    x, y, z = xyz[np.argmax(xyz[:, 2])]
    (tmp_path / "pocket.pdb").write_text(
        f"ATOM      1  CA  ALA A   1    {x:8.3f}{y:8.3f}{z + 5:8.3f}  1.00  0.00           C  \nEND\n"
    )
    results = []
    for run in range(2):
        rows = []
        for i, text in enumerate(smiles):
            ligand = Chem.MolFromSmiles(text)
            if run and i:
                text = Chem.MolToSmiles(ligand, canonical=False, rootedAtAtom=i + 2)
            rows.append(f"lig{i},{text}")
        (tmp_path / "input.csv").write_text("\n".join(rows))
        destination = tmp_path / f"run-{run}"
        args = inputs.copy()
        args[args.index("--out") + 1] = str(destination)
        assert main(args + ["--intermediates", "off", "--budget", "6"]) == 0
        with (destination / "candidates.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        results.append({(r["id_a"], r["id_b"]): r["reason"] for r in rows})
    assert len(results[0]) == 6 and results[0] == results[1]
    assert all(
        status == "selected" for (a, b), status in results[0].items() if "lig0" not in (a, b)
    )
