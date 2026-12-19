"""Portable system and engine preflight contracts, independent of engine installs."""

import json
import shutil

import networkx as nx
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper import cli, fep


def _plan(folder, *, bridge=False, omitted=False):
    # The O/S linker substitution costs 14 heavy atoms. A capped core can bridge
    # the two groups while retaining a single pose for each original ligand.
    rows = [
        "ref,NC(=O)c1ccc(Oc2ccccc2)cc1",
        "fluoro,NC(=O)c1ccc(Oc2ccc(F)cc2)cc1",
        "chloro,NC(=O)c1ccc(Oc2ccc(Cl)cc2)cc1",
    ]
    if bridge:
        rows.append("thio,NC(=O)c1ccc(Sc2ccccc2)cc1")
    if omitted:
        rows.append("missing_anchor,CCC")
    ref = Chem.AddHs(Chem.MolFromSmiles(rows[0].split(",")[1]))
    assert AllChem.EmbedMolecule(ref, randomSeed=42) == 0
    with Chem.SDWriter(str(folder / "ref.sdf")) as writer:
        writer.write(ref)
    (folder / "ligands.csv").write_text("\n".join(rows))
    xyz = ref.GetConformer().GetPositions()[: ref.GetNumHeavyAtoms()]
    x, y, z = xyz[np.argmax(xyz[:, 2])]
    (folder / "protein.pdb").write_text(
        f"ATOM      1  CA  ALA A   1    {x:8.3f}{y:8.3f}{z + 6:8.3f}  1.00  0.00           C  \n"
        f"ATOM      2  HA  ALA A   1    {x:8.3f}{y:8.3f}{z + 7:8.3f}  1.00  0.00           H  \n"
        "HETATM    3  O   HOH B   2       0.000   0.000   0.000  1.00  0.00           O  \n"
        "HETATM    4 ZN    ZN B   3       0.000   0.000   0.000  0.00  0.00          Zn  \nEND\n"
    )
    out = folder / "network"
    args = [
        "--csv",
        str(folder / "ligands.csv"),
        "--reference",
        str(folder / "ref.sdf"),
        "--pdb",
        str(folder / "protein.pdb"),
        "--out",
        str(out),
        "--budget",
        "4" if bridge else "2",
        "--workers",
        "1",
        "--conformers",
        "2",
        "--min-fraction",
        "0.5",
        "--intermediates",
        "bridge",
    ]
    assert cli.main(args) == (3 if omitted else 0)
    return out


@pytest.fixture(scope="module")
def original_plan(tmp_path_factory):
    return _plan(tmp_path_factory.mktemp("plan"))


@pytest.fixture
def bundle(tmp_path, original_plan):
    return shutil.copytree(original_plan, tmp_path / "bundle")


def _json(path):
    return json.loads(path.read_text())


class Adapter:
    """Return transparent synthetic preflight results for these neutral ligands."""

    def __init__(self, folder, protein, mols, *, platform):
        assert platform in ("cpu", "cuda")
        self.folder = folder
        self.charges = {k: [0.0] * m.GetNumAtoms() for k, m in mols.items()}

    def prepare(self, tag, a, b, full, smoke):
        legs = {}
        for leg in ("complex", "solvent"):
            endpoints = [{"lambda": state, "potential_kj_mol": 1.25} for state in (0, 1)]
            if smoke:
                for endpoint in endpoints:
                    endpoint.update(md_steps=5, final_potential_kj_mol=1.5)
            legs[leg] = {"endpoints": endpoints}
        return {"legs": legs, "all_atom_pairs": [list(pair) for pair in full.items()]}

    def finalize(self, edges):
        (self.folder / "launch.json").write_text(json.dumps(edges))


def test_all_atom_sdf_manifest_and_both_json_partitions(original_plan):
    root = original_plan
    data, mols = fep.load_bundle(root)
    assert len(data["edges"]) == 2 and len(data["alternatives"]) == 1
    pdb = (root / "common/protein.pdb").read_text()
    assert " HA " in pdb and "HOH" not in pdb and "ZN" not in pdb
    ref = Chem.SDMolSupplier(str(root.parent / "ref.sdf"), removeHs=False)[0]

    def xyz(mol):
        return mol.GetConformer().GetPositions()

    ref_key = next(k for k, info in data["ligands"].items() if info["id"] == "ref")
    np.testing.assert_array_equal(xyz(mols[ref_key]), xyz(ref))
    for edge in data["edges"]:
        tag = edge["tag"]
        record = _json(root / "pairs" / f"{tag}.json")
        assert record["schema_version"] == 2 and record["index_base"] == 0
        pair = list(Chem.SDMolSupplier(str(root / "pairs" / f"{tag}.sdf"), removeHs=False))
        assert len(pair) == 2
        heavy = dict(record["atom_pairs"])
        full = dict(record["all_atom_pairs"])
        assert heavy.items() < full.items()
        for col, side in enumerate(("a", "b")):
            ligand = pair[col]
            assert ligand.GetProp("_Name") == data["ligands"][edge[side]]["id"]
            np.testing.assert_array_equal(xyz(ligand), xyz(mols[edge[side]]))
            n = ligand.GetNumHeavyAtoms()
            assert n < ligand.GetNumAtoms()
            for atom in ligand.GetAtoms():
                assert (atom.GetAtomicNum() == 1) == (atom.GetIdx() >= n)
                assert not atom.GetNumImplicitHs()
            for prefix, count in (("", n), ("all_", ligand.GetNumAtoms())):
                mapped = [p[col] for p in record[prefix + "atom_pairs"]]
                assert sorted(mapped + record[prefix + "unmapped_" + side]) == list(range(count))
        for i, j in full.items() - heavy.items():
            a, b = pair[0].GetAtomWithIdx(i), pair[1].GetAtomWithIdx(j)
            assert a.GetAtomicNum() == b.GetAtomicNum() == 1
            assert heavy[a.GetNeighbors()[0].GetIdx()] == b.GetNeighbors()[0].GetIdx()


def test_bridge_smoke_once_per_category_and_no_overwrite(tmp_path):
    root = _plan(tmp_path, bridge=True)
    data, mols = fep.load_bundle(root)
    helpers = {k for k, v in data["ligands"].items() if v["intermediate"]}
    assert len(helpers) == 1
    report = fep.prepare(root, "openfe", adapter_class=Adapter)
    assert report["connected"] and not report["failed"]
    assert report["smoke_tested"] == ["intermediate", "original"]
    assert len(report["prepared"]) == report["budget"] == 4
    tested = [e for e in report["prepared"] if e["smoke"]]
    assert len(tested) == 2
    assert sum(bool({e["a"], e["b"]} & helpers) for e in tested) == 1
    graph = nx.Graph((a, b) for _, a, b in _json(root / "openfe/launch.json"))
    assert set(graph) == set(mols) and nx.is_tree(graph)
    assert graph.degree(next(iter(helpers))) == 2
    charges = root / "common/charges/openfe.json"
    assert charges.read_bytes() == (root / "openfe/charges.json").read_bytes()
    assert set(_json(charges)["charges"]) == set(mols)
    with pytest.raises(ValueError):
        fep.prepare(root, "openfe", adapter_class=Adapter)
    assert _json(root / "openfe/report.json") == report
    other = fep.prepare(root, "cufep", smoke=False, adapter_class=Adapter, platform="cpu")
    assert other["production_platform"] == "cpu"
    assert other["smoke_tested"] == [] and not any(e["smoke"] for e in other["prepared"])
    assert (root / "common/charges/cufep.json").exists()


def test_omitted_input_is_not_a_connected_plan(tmp_path):
    root = _plan(tmp_path, omitted=True)
    report = fep.prepare(root, "openfe", adapter_class=Adapter)
    assert report["excluded_inputs"] == ["missing_anchor"]
    assert len(report["components"]) == 1 and not report["connected"]


def test_different_heavy_correspondence_rejected_and_alternate_reconnects(bundle):
    class Mismatch(Adapter):
        def prepare(self, tag, a, b, full, smoke):
            if tag == "00001":
                i, j = sorted(full)[:2]
                full[i], full[j] = full[j], full[i]  # same cardinality and atom sets
            return super().prepare(tag, a, b, full, smoke)

    data, _ = fep.load_bundle(bundle)
    report = fep.prepare(bundle, "cufep", adapter_class=Mismatch)
    assert report["connected"] and len(report["failed"]) == 1
    assert "heavy mapping" in report["failed"][0]["error"]
    launch = _json(bundle / "cufep/launch.json")
    assert len(launch) == len(data["edges"]) == 2
    assert all(tag != "00001" for tag, _, _ in launch)
    alt = data["alternatives"][0]
    assert any(tag.startswith("R") and (a, b) == (alt["a"], alt["b"]) for tag, a, b in launch)
    assert sum(e["smoke"] for e in report["prepared"]) == 1


def test_one_failed_bridge_leg_prunes_the_other(tmp_path):
    root = _plan(tmp_path, bridge=True)
    data, _ = fep.load_bundle(root)
    helper = next(k for k, v in data["ligands"].items() if v["intermediate"])
    fail, prune = [e["tag"] for e in data["edges"] if helper in {e["a"], e["b"]}]

    class Partial(Adapter):
        def prepare(self, tag, *args):
            if tag == fail:
                raise RuntimeError("setup failed")
            return super().prepare(tag, *args)

    report = fep.prepare(root, "openfe", adapter_class=Partial)
    assert not report["connected"] and len(report["components"]) == 2
    assert report["pruned"] == [prune]
    assert helper not in _json(root / "openfe/charges.json")["charges"]
    assert all(helper not in (a, b) for _, a, b in _json(root / "openfe/launch.json"))


@pytest.mark.parametrize("problem", ["leg", "lambda", "energy", "smoke", "charge", "duplicate"])
def test_rejected_preflight_never_launches(bundle, problem):
    class Broken(Adapter):
        def prepare(self, tag, a, b, full, smoke):
            result = super().prepare(tag, a, b, full, smoke)
            legs = result["legs"]
            endpoint = legs["solvent"]["endpoints"][1]
            if problem == "leg":
                del legs["complex"]
            elif problem == "lambda":
                endpoint["lambda"] = 0
            elif problem == "energy":
                endpoint["potential_kj_mol"] = float("inf")
            elif problem == "smoke":
                endpoint["md_steps"] = 0
            elif problem == "charge":
                self.charges[a][0] = 1.0
            else:
                result["all_atom_pairs"].append(result["all_atom_pairs"][0])
            return result

    report = fep.prepare(bundle, "openfe", adapter_class=Broken)
    assert len(report["failed"]) == 3 and report["prepared"] == []
    assert report["smoke_tested"] == [] and not report["connected"]
    assert _json(bundle / "openfe/launch.json") == []


@pytest.mark.parametrize("file", ["protein.pdb", "ligands.sdf"])
def test_checksum_tampering_stops_before_setup(bundle, file):
    path = bundle / "common" / file
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        fep.prepare(bundle, "openfe", adapter_class=Adapter)
    assert not (bundle / "openfe").exists()


def test_pair_tampering_and_incomplete_alternate(bundle):
    path = bundle / "pairs/00001.json"
    original = path.read_text()
    row = json.loads(original)
    row["all_atom_pairs"].pop()
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="disagree"):
        fep.load_bundle(bundle)
    path.write_text(original)
    path = bundle / "common/manifest.json"
    data = _json(path)
    data["alternatives"][0]["all_atom_pairs"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="partition"):
        fep.load_bundle(bundle)


def test_hydrogen_permutation_across_different_parents_is_rejected(bundle):
    data, mols = fep.load_bundle(bundle)
    alt = data["alternatives"][0]
    ligand = mols[alt["a"]]
    hydrogens = {}
    for pair in alt["all_atom_pairs"]:
        atom = ligand.GetAtomWithIdx(pair[0])
        if atom.GetAtomicNum() == 1:
            hydrogens[atom.GetNeighbors()[0].GetIdx()] = pair
    a, b, *_ = hydrogens.values()
    a[1], b[1] = b[1], a[1]
    (bundle / "common/manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hydrogen"):
        fep.load_bundle(bundle)


def test_existing_shared_charge_file_prevents_publication(bundle):
    path = bundle / "common/charges/openfe.json"
    path.parent.mkdir()
    path.write_text("existing")
    with pytest.raises((ValueError, FileExistsError)):
        fep.prepare(bundle, "openfe", adapter_class=Adapter)
    assert path.read_text() == "existing" and not (bundle / "openfe").exists()


def test_cli_preflight_error_is_actionable(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("FASTMAPPER_OPENFE_PYTHON", raising=False)
    assert fep.main(["prepare", "--input", str(tmp_path), "--engine", "openfe"]) == 2
    error = capsys.readouterr().err
    assert "manifest.json" in error and "Traceback" not in error
    assert not (tmp_path / "openfe").exists()


def test_prepare_rejects_pair_sdf_not_matching_manifest(bundle):
    path = bundle / "pairs" / "00001.sdf"
    a, b = Chem.SDMolSupplier(str(path), removeHs=False)
    # A changed hydrogen coordinate does not affect any heavy-atom check.
    a.GetConformer().SetAtomPosition(a.GetNumAtoms() - 1, [3.0, 4.0, 5.0])
    with Chem.SDWriter(str(path)) as writer:
        writer.write(a)
        writer.write(b)
    with pytest.raises(ValueError, match="Pair 00001"):
        fep.prepare(bundle, "openfe", adapter_class=Adapter)
    assert not (bundle / "openfe").exists()
