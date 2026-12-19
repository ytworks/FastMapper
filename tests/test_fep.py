"""Portable system and engine preflight contracts, independent of engine installs."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper import cli, fep


def _plan(
    folder, *, bridge=False, omitted=False, provisional=False, reference_id="ref", zero_zn=False
):
    # The O/S linker substitution costs 14 heavy atoms. A capped core can bridge
    # the two groups while retaining a single pose for each original ligand.
    rows = [
        f"{reference_id},NC(=O)c1ccc(Oc2ccccc2)cc1",
        "fluoro,NC(=O)c1ccc(Oc2ccc(F)cc2)cc1",
        "chloro,NC(=O)c1ccc(Oc2ccc(Cl)cc2)cc1",
    ]
    if bridge:
        rows.append("thio,NC(=O)c1ccc(Sc2ccccc2)cc1")
    if provisional:
        rows.append("ambiguous,NC(=O)c1ccc(Oc2ccc(C(O)C)cc2)cc1")
    if omitted:
        rows.append("missing_anchor,CCC")
    ref = Chem.AddHs(Chem.MolFromSmiles(rows[0].split(",")[1]))
    assert AllChem.EmbedMolecule(ref, randomSeed=42) == 0
    with Chem.SDWriter(str(folder / "ref.sdf")) as writer:
        writer.write(ref)
    (folder / "ligands.csv").write_text("\n".join(rows))
    xyz = ref.GetConformer().GetPositions()[: ref.GetNumHeavyAtoms()]
    x, y, z = xyz[np.argmax(xyz[:, 2])]
    protein = (
        f"ATOM      1  CA  ALA A   1    {x:8.3f}{y:8.3f}{z + 6:8.3f}  1.00  0.00           C  \n"
        f"ATOM      2  HA  ALA A   1    {x:8.3f}{y:8.3f}{z + 7:8.3f}  1.00  0.00           H  \n"
        "HETATM    3  O   HOH B   2       0.000   0.000   0.000  1.00  0.00           O  \n"
    )
    if zero_zn:
        protein += (
            "HETATM    4 ZN    ZN B   3       0.000   0.000   0.000  0.00  0.00          Zn  \n"
        )
    (folder / "protein.pdb").write_text(protein + "END\n")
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
    if provisional:
        args[args.index("--budget") + 1] = "3"
        args.append("--allow-undefined-stereo")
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

    def discard(self, tag):
        pass


def test_zero_occupancy_zinc_is_retained_and_blocks_both_engines(tmp_path):
    with pytest.warns(RuntimeWarning, match="1 zero-occupancy"):
        root = _plan(tmp_path, zero_zn=True)
    assert "ZN" in (root / "common/protein.pdb").read_text()
    protein = _json(root / "common/manifest.json")["protein"]
    assert protein["unsupported_heterogens"] == ["ZN B   3"]
    assert protein["zero_occupancy_atoms"] == [
        {"input_line": 4, "segment": 2, "residue": "ZN B   3", "atom": "ZN"}
    ]
    for engine in ("openfe", "cufep"):
        with pytest.raises(ValueError, match="Unsupported receptor heterogens.*ZN"):
            fep.prepare(root, engine, adapter_class=Adapter)
        assert not (root / engine).exists()


def test_all_atom_sdf_manifest_and_both_json_partitions(original_plan):
    root = original_plan
    data, mols = fep.load_bundle(root)
    assert len(data["edges"]) == 2 and len(data["alternatives"]) == 1
    pdb = (root / "common/protein.pdb").read_text()
    assert " HA " in pdb and "HOH" not in pdb and not data["protein"]["zero_occupancy_atoms"]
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
    assert {p.name for p in (bundle / "openfe").iterdir()} == {"report.json"}
    assert not (bundle / "common/charges/openfe.json").exists()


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


def test_provisional_alternative_only_rejects_its_pair(bundle):
    from concurrent.futures import ThreadPoolExecutor

    from fastmapper.atoms import heavy_view, identity, partition
    from fastmapper.mcs import Search

    # The unassigned ring stereocenters become opposite after an SDF round trip.
    mols = [
        Chem.AddHs(Chem.MolFromSmiles(smiles))
        for smiles in ("CC(=O)N1CCC([C@@H](C)N)CC1F", "CC(=O)N1CCC(C(C)(C)C)CC1F")
    ]
    for m in mols:
        assert AllChem.EmbedMolecule(m, randomSeed=1) == 0
    with ThreadPoolExecutor(1) as pool:
        search = Search([heavy_view(m) for m in mols], 1, pool)
        search.evaluate([(0, 1)])
        mapping = search.results[0, 1].options[0]
    common = bundle / "common"
    manifest = _json(common / "manifest.json")
    manifest["settings"]["allow_undefined_stereo"] = True
    path = common / "ligands.sdf"
    existing = list(Chem.SDMolSupplier(str(path), removeHs=False))
    from hashlib import sha256

    with Chem.SDWriter(str(path)) as out:
        for m in existing:
            out.write(m)
        for name, m in zip(("L00004", "L00005"), mols):
            m.SetProp("_Name", name)
            m.SetProp("FastMapper_ID", name)
            manifest["ligands"][name] = {
                "id": name,
                "smiles": identity(m),
                "undefined_stereo": True,
                "formal_charge": 0,
                "intermediate": False,
            }
            out.write(m)
    manifest["sha256"]["ligands.sdf"] = sha256(path.read_bytes()).hexdigest()
    alt = dict(a="L00004", b="L00005", tag=None, quality=1, **partition(*mols, mapping))
    manifest["alternatives"].append(alt)
    path = common / "manifest.json"
    path.write_text(json.dumps(manifest, default=int))

    class RejectOne(Adapter):
        def prepare(self, tag, a, b, full, smoke):
            assert a != "L00004" and b != "L00005"
            if tag == "00001":
                raise ValueError("force fallback")
            return super().prepare(tag, a, b, full, smoke)

    report = fep.prepare(bundle, "openfe", adapter_class=RejectOne)
    assert len(report["prepared"]) == 2
    assert any("Undefined stereo" in e["error"] for e in report["failed"])
    alt["all_atom_pairs"].pop()
    path.write_text(json.dumps(manifest, default=int))
    with pytest.raises(ValueError, match="partition"):
        fep.load_bundle(bundle)


def test_no_hardlinks_and_interrupted_publication(bundle, monkeypatch):
    import errno

    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "no hard links")

    monkeypatch.setattr(os, "link", unsupported)
    report = fep.prepare(bundle, "openfe", adapter_class=Adapter)
    shared = bundle / "common/charges/openfe.json"
    assert shared.read_bytes() == (bundle / "openfe/charges.json").read_bytes()
    shared.unlink()

    class NoRun(Adapter):
        def __init__(self, *args, **kwargs):
            pytest.fail("should only restore the missing charge file")

    assert fep.prepare(bundle, "openfe", adapter_class=NoRun) == report
    assert shared.read_bytes() == (bundle / "openfe/charges.json").read_bytes()
    shared.unlink()
    (bundle / "openfe/charges.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        fep.prepare(bundle, "openfe", adapter_class=NoRun)
    assert not shared.exists()


def test_missing_sqm_does_not_publish(bundle, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "sqm" else name)
    with pytest.raises(RuntimeError, match="sqm"):
        fep.prepare(bundle, "openfe")
    assert not (bundle / "openfe").exists()
    assert not (bundle / "common/charges/openfe.json").exists()
    assert fep.prepare(bundle, "openfe", adapter_class=Adapter)["prepared"]


def test_exception_in_native_environment_is_fatal(bundle):
    class Missing(Adapter):
        def prepare(self, *args):
            raise ModuleNotFoundError("missing toolkit")

    with pytest.raises(ModuleNotFoundError):
        fep.prepare(bundle, "cufep", adapter_class=Missing)
    assert not (bundle / "cufep").exists()


def test_provisional_selected_keeps_definite_jobs(tmp_path):
    root = _plan(tmp_path, provisional=True)
    manifest, _ = fep.load_bundle(root)
    (key,) = [k for k, v in manifest["ligands"].items() if v["undefined_stereo"]]
    assert any(key in {e["a"], e["b"]} for e in manifest["edges"])
    report = fep.prepare(root, "openfe", adapter_class=Adapter)
    assert [key] in report["components"]
    assert report["prepared"] and not report["connected"]
    assert all(key not in {e["a"], e["b"]} for e in report["prepared"])
    assert any("Undefined stereochemistry" in row["error"] for row in report["failed"])


def test_provisional_identity_preserves_isotopes_and_declared_centers():
    info = {"undefined_stereo": True, "smiles": "C[C@H](N)C(F)CC"}

    def matches(smiles):
        return fep._matches_ligand(Chem.AddHs(Chem.MolFromSmiles(smiles)), info)

    assert matches("C[C@H](N)[C@H](F)CC")
    assert matches("C[C@H](N)[C@@H](F)CC")
    assert not matches("C[C@@H](N)[C@H](F)CC")
    assert not matches("[13CH3][C@H](N)[C@H](F)CC")
    assert not matches("[2H]C[C@H](N)[C@H](F)CC")


def test_reject_plan_changed_during_input_validation(bundle, monkeypatch):
    read = fep.load_bundle

    def changed(root):
        result = read(root)
        path = root / "common/manifest.json"
        path.write_bytes(path.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(fep, "load_bundle", changed)
    with pytest.raises(ValueError, match="Input changed"):
        fep.prepare(bundle, "openfe", adapter_class=Adapter)
    assert not (bundle / "openfe").exists()


def test_recovery_ignores_unrelated_report(bundle):
    out = bundle / "cufep"
    out.mkdir()
    (out / "report.json").write_text("[]")
    with pytest.raises(ValueError, match="not an empty directory"):
        fep.prepare(bundle, "cufep", adapter_class=Adapter)
    assert _json(out / "report.json") == []


def test_recovery_rejects_modified_native_jobs(bundle):
    from fastmapper.publication import digest

    out = bundle / "openfe"
    report = fep.prepare(bundle, "openfe", adapter_class=Adapter)
    report["receptor"] = {"chains": 1, "warnings": []}
    (out / "report.json").write_text(json.dumps(report))
    job = out / "complex.json"
    job.write_bytes(b"approved")
    (out / "validated.json").write_text(json.dumps({job.name: digest(job)}))
    shared = bundle / "common/charges/openfe.json"
    shared.unlink()
    job.write_bytes(b"modified")
    with pytest.raises(ValueError, match="complex.json"):
        fep.prepare(bundle, "openfe")
    assert not shared.exists()
    job.write_bytes(b"approved")
    assert fep.prepare(bundle, "openfe") == report


def _child_env(**extra):
    return dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(Path(fep.__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
        ),
        **extra,
    )


def test_utf8_and_charge_order_under_other_locales(tmp_path):
    root = _plan(tmp_path, reference_id="化合物3")
    outputs = []
    for seed in ("4", "77"):
        copy = shutil.copytree(root, tmp_path / seed)
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from test_fep import Adapter, fep; import sys; "
                    "fep.prepare(sys.argv[1], 'openfe', adapter_class=Adapter)"
                ),
                str(copy),
            ],
            env=_child_env(
                LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", PYTHONHASHSEED=seed
            ),
            timeout=30,
            check=True,
        )
        outputs.append((copy / "openfe/charges.json").read_bytes())
    assert outputs[0] == outputs[1]
    charges = json.loads(outputs[0])["charges"]
    assert list(charges) == sorted(charges)


def test_exclusive_lock_released_on_crash(bundle):
    from fastmapper.publication import engine_lock

    script = """
from pathlib import Path
import os,sys
from fastmapper.publication import engine_lock
try:
    with engine_lock(Path(sys.argv[1]),"openfe"):
        os._exit(42)
except FileExistsError:
    os._exit(43)
"""

    def crash():
        return subprocess.run(
            [sys.executable, "-c", script, str(bundle)], env=_child_env(), check=False, timeout=30
        ).returncode

    with engine_lock(bundle, "openfe"):
        assert crash() == 43
        with engine_lock(bundle, "cufep"):
            pass
    assert crash() == 42
    assert fep.prepare(bundle, "openfe", adapter_class=Adapter)["prepared"]


def test_missing_shared_charges_recover_only_for_matching_inputs(bundle, monkeypatch):
    def interrupt(*args):
        raise InterruptedError("power loss")

    with monkeypatch.context() as patches:
        patches.setattr(fep, "share_charges", interrupt)
        with pytest.raises(InterruptedError):
            fep.prepare(bundle, "cufep", adapter_class=Adapter)
    assert (bundle / "cufep/charges.json").exists()
    assert not (bundle / "common/charges/cufep.json").exists()
    with pytest.raises(ValueError, match="settings"):
        fep.prepare(bundle, "cufep", smoke=False, adapter_class=Adapter)
    path = bundle / "common/manifest.json"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        fep.prepare(bundle, "cufep", adapter_class=Adapter)
    path.write_bytes(original)
    report = fep.prepare(bundle, "cufep", adapter_class=Adapter)
    assert _json(bundle / "cufep/report.json") == report
    assert (bundle / "common/charges/cufep.json").read_bytes() == (
        bundle / "cufep/charges.json"
    ).read_bytes()


def test_exclusive_copy_refuses_intervening_writer(bundle, monkeypatch):
    import errno

    path = bundle / "common/charges/openfe.json"

    def unavailable(source, destination):
        assert destination == path
        path.write_bytes(b"other writer")
        raise OSError(errno.EXDEV, "cross device")

    monkeypatch.setattr(os, "link", unavailable)
    with pytest.raises(FileExistsError):
        fep.prepare(bundle, "openfe", adapter_class=Adapter)
    assert path.read_bytes() == b"other writer"
    assert (bundle / "openfe/report.json").exists()
