import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper.engines import openfe


def topology(mol, offset):
    atoms = []
    residue = SimpleNamespace(atoms=lambda: iter(atoms))
    for i, atom in enumerate(mol.GetAtoms(), offset):
        element = SimpleNamespace(atomic_number=atom.GetAtomicNum())
        atoms.append(SimpleNamespace(index=i, element=element, residue=residue))
    return SimpleNamespace(atoms=lambda: iter([None] * offset + atoms))


def test_native_constraint_demap_accepts_h_only():
    a, b = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in ("CCO", "OCC")]
    requested = {0: 2, 1: 1, 2: 0, 3: 6}
    factory = SimpleNamespace(
        _old_topology=topology(a, 25),
        _new_topology=topology(b, 800),
        _core_old_to_new_map={25: 802, 26: 801, 27: 800},
    )
    assert openfe._native_mapping(factory, a, b, requested) == {0: 2, 1: 1, 2: 0}
    del factory._core_old_to_new_map[26]
    with pytest.raises(ValueError, match="heavy-atom map"):
        openfe._native_mapping(factory, a, b, requested)
    factory._core_old_to_new_map[26] = 802
    with pytest.raises(ValueError, match="reassigned"):
        openfe._native_mapping(factory, a, b, requested)


def test_charge_roundtrip_checks_equivalent_atom_order():
    ligand = Chem.AddHs(Chem.MolFromSmiles("CC"))
    assert AllChem.EmbedMolecule(ligand, randomSeed=222) == 0
    openfe._verify_ligand(ligand, Chem.Mol(ligand))
    reordered = Chem.RenumberAtoms(ligand, [0, 1, 3, 2, 4, 5, 6, 7])
    with pytest.raises(ValueError, match="atom order"):
        openfe._verify_ligand(ligand, reordered)


def test_unsupported_openfe_version_fails_before_setup(monkeypatch, tmp_path):
    monkeypatch.setattr(openfe, "version", lambda _: "1.0.0")
    with pytest.raises(RuntimeError, match="1.13.0"):
        openfe.Adapter(tmp_path, tmp_path / "fake.pdb", {})
    assert not list(tmp_path.iterdir())


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setitem(
        sys.modules,
        "openfe",
        SimpleNamespace(
            LigandAtomMapping=lambda a, b, componentA_to_componentB: componentA_to_componentB
        ),
    )
    instance = object.__new__(openfe.Adapter)
    instance.folder = tmp_path / "staged inputs"
    instance.folder.mkdir()
    instance.prepared, instance.components, instance.charges, instance.repair = {}, {}, {}, {}
    instance.ligands = {"A": None, "B": None, "C": None}
    names = []

    def charge(name, mol):
        assert name not in names
        names.append(name)
        return SimpleNamespace(total_charge=0), [-0.5, 0.5]

    monkeypatch.setattr(openfe, "_charge", charge)
    return instance


def test_failed_leg_is_not_published_or_scheduled(adapter, monkeypatch):
    def setup(path, leg, mapping, smoke):
        path.write_text("{}")
        return (mapping if leg == "complex" else {2: 1}), {}

    monkeypatch.setattr(adapter, "_leg", setup)
    with pytest.raises(ValueError, match="disagree"):
        adapter.prepare("00001", "A", "B", {0: 1}, False)
    with pytest.raises(ValueError, match="unvalidated"):
        adapter.finalize([("00001", "A", "B")])
    assert not list(adapter.folder.iterdir())


def test_staged_pair_honors_umask_and_can_be_retried(adapter, monkeypatch):
    def setup(path, leg, mapping, smoke):
        path.write_text("{}")
        return mapping, {}

    monkeypatch.setattr(adapter, "_leg", setup)
    sample = adapter.folder / "sample"
    sample.mkdir()
    staged = adapter.folder / "00001"
    adapter.prepare("00001", "A", "B", {0: 1}, False)
    assert staged.stat().st_mode == sample.stat().st_mode
    adapter.discard("00001")
    adapter.discard("00001")
    adapter.discard("sample")
    assert not staged.exists() and sample.exists() and not adapter.prepared
    adapter.prepare("00001", "A", "B", {0: 1}, True)
    assert staged.exists() and adapter.prepared == {"00001": ("A", "B")}


def test_both_legs_cached_charges_and_relocatable_scripts(adapter, monkeypatch, tmp_path):
    def setup(path, leg, mapping, smoke):
        assert path.stem == leg
        path.write_text("{}")
        return mapping, {"smoke": smoke}

    monkeypatch.setattr(adapter, "_leg", setup)
    report = adapter.prepare("00001", "A", "B", {0: 2}, True)
    assert report["legs"] == {"complex": {"smoke": True}, "solvent": {"smoke": True}}
    json.dumps(report, allow_nan=False)
    adapter.prepare("00002", "A", "C", {2: 0}, False)
    assert set(adapter.charges) == {"A", "B", "C"}
    adapter.finalize([("00001", "A", "B")])
    stub = tmp_path / "openfe"
    stub.write_text(
        '#!/bin/sh\necho "$@" >> calls\n'
        'if [ "$1" = quickrun ]; then mkdir -p "$4"; echo "{}" > "$6"; fi\n'
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    for script in ("run.sh", "analyze.sh"):
        subprocess.run([adapter.folder / script], cwd=tmp_path, check=True)
    lines = (adapter.folder / "calls").read_text().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("quickrun 00001/solvent.json")
    assert lines[1].startswith("quickrun 00001/complex.json")
    assert lines[2].startswith("gather --report=ddg")
    assert "00002" not in "".join(lines)


def test_launcher_rejects_changed_inputs_before_any_job(adapter, monkeypatch, tmp_path):
    def setup(path, leg, mapping, smoke):
        path.write_text("{}")
        return mapping, {}

    monkeypatch.setattr(adapter, "_leg", setup)
    adapter.prepare("00001", "A", "B", {0: 2}, False)
    adapter.finalize([("00001", "A", "B")])
    (adapter.folder / "00001" / "complex.json").write_text('{"edited": true}')
    result = subprocess.run(
        [adapter.folder / "run.sh"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode != 0 and "changed after validation" in result.stderr
    assert not (adapter.folder / "runs").exists()


def test_endpoint_nonfinite_energy_rejected(monkeypatch):
    calls = []

    class Context:
        def getParameters(self):
            return ["lambda_sterics_core", "lambda_electrostatics_core", "other"]

        def setParameter(self, name, value):
            assert name.startswith("lambda_")
            calls.append(value)

        def setPositions(self, xyz):
            pass

        def getState(self, getEnergy):
            q = SimpleNamespace(value_in_unit=lambda unit: 0.0 if calls[-1] == 0 else float("nan"))
            return SimpleNamespace(getPotentialEnergy=lambda: q)

    monkeypatch.setitem(
        sys.modules,
        "openmm",
        SimpleNamespace(
            unit=SimpleNamespace(kilojoule_per_mole=1),
            Platform=SimpleNamespace(getPlatformByName=lambda name: name),
            Context=lambda *args: Context(),
            LangevinMiddleIntegrator=lambda *args: SimpleNamespace(
                setRandomNumberSeed=lambda n: None
            ),
        ),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        openfe._probe(None, None, False)
    assert calls == [0, 0, 1, 1]


@pytest.mark.skipif(
    os.environ.get("FASTMAPPER_TEST_OPENFE") != "1",
    reason="Set FASTMAPPER_TEST_OPENFE=1 in the OpenFE 1.13.0 environment",
)
def test_native_openfe_both_legs(tmp_path):
    """A small synthetic setup exercises real parameterization and CPU dynamics."""
    import openfe as ofe

    protein = Chem.AddHs(Chem.MolFromSequence("AAA"))
    a = Chem.AddHs(Chem.MolFromSmiles("Fc1ccccc1"))
    for mol in (protein, a):
        assert AllChem.EmbedMolecule(mol, randomSeed=733) == 0
        AllChem.MMFFOptimizeMolecule(mol)
    pdb = tmp_path / "tripeptide.pdb"
    Chem.MolToPDBFile(Chem.RemoveHs(protein), str(pdb), flavor=2)
    conf = a.GetConformer()
    conf.SetPositions(conf.GetPositions() + [0, 0, 8])
    b = Chem.Mol(a)
    b.GetAtomWithIdx(0).SetAtomicNum(17)
    Chem.SanitizeMol(b)
    xyz = conf.GetPositions()
    xyz[0] += 0.3 * (xyz[0] - xyz[1])
    b.GetConformer().SetPositions(xyz)
    full_map = {i: i for i in range(1, a.GetNumAtoms())}
    engine = openfe.Adapter(tmp_path, pdb, {"A": a, "B": b}, platform="cpu")
    report = engine.prepare("00001", "A", "B", full_map, True)
    json.dumps(report, allow_nan=False)
    assert len(engine.charges["A"]) == a.GetNumAtoms()
    assert report["receptor"]["added_hydrogens"] > 0
    for leg in ("complex", "solvent"):
        job = ofe.Transformation.from_json(tmp_path / "00001" / f"{leg}.json")
        assert job.mapping.componentA_to_componentB == full_map
        assert job.protocol.settings.engine_settings.compute_platform.lower() == "cpu"
        assert ("protein" in job.stateA.components) == (leg == "complex")
        endpoints = report["legs"][leg]["endpoints"]
        assert [s["lambda"] for s in endpoints] == [0, 1]
        assert all(s["md_steps"] == 10 for s in endpoints)
