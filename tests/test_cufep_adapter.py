"""CPU-only interface tests. cuFEP, the force fields and OpenMM are optional."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper.engines import cufep

REQUEST = {0: 0, 1: 1, 3: 3, 4: 4}
NATIVE = {0: 0, 1: 1, 3: 4, 4: 3}
KEPT = {0: 0, 1: 1, 3: 4}


def ligand(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    return mol


def test_validate_ligand_preserves_indices_isotopes_and_stereo():
    a = ligand("CCO")
    permuted = Chem.RenumberAtoms(a, [0, 1, 2, 4, 3, 5, 6, 7, 8])
    with pytest.raises(ValueError, match="atom order"):
        cufep._validate_ligand(a, permuted)
    permuted = Chem.Mol(a)
    permuted.GetAtomWithIdx(3).SetIsotope(2)
    with pytest.raises(ValueError, match="isotopes"):
        cufep._heavy(a, permuted, REQUEST)
    with pytest.raises(ValueError, match="incompatible parents"):
        cufep._heavy(a, a, {0: 0, 1: 1, 3: 6})


def test_only_native_hydrogens_can_be_demapped():
    a, b = ligand("CCO"), ligand("CCN")
    info = {"legs": {leg: {"mapping": KEPT} for leg in ("solvent", "complex")}}
    assert cufep._effective(a, b, NATIVE, info) == KEPT
    for changed, reason in [
        ({0: 0}, "heavy-atom map"),
        (REQUEST, "reassigned"),
        (NATIVE, "disagree between legs"),
    ]:
        info["legs"]["solvent"]["mapping"] = changed
        with pytest.raises(ValueError, match=reason):
            cufep._effective(a, b, NATIVE, info)


@pytest.fixture
def native(monkeypatch, tmp_path):
    """Fake the native boundaries while retaining the actual SDF round trip."""
    calls = []

    def load_ligands(path):
        (mol,) = Chem.SDMolSupplier(str(path), removeHs=False)
        n = mol.GetNumAtoms()
        charges = SimpleNamespace(m_as=lambda unit: [0.1, -0.1] + [0.0] * (n - 2))
        return [
            SimpleNamespace(
                name=mol.GetProp("_Name"),
                n_atoms=n,
                to_rdkit=lambda: mol,
                offmol=SimpleNamespace(partial_charges=charges),
            )
        ]

    def resolve(cfg, protein):
        calls.append("resolve")
        return cfg, SimpleNamespace(warnings=[]), object()

    def config(data):
        assert data["forcefield"]["ligand"] == "openff-2.2.1"
        return SimpleNamespace(
            mapping=SimpleNamespace(settings=lambda: data["mapping"]),
            solvation=SimpleNamespace(box_shape="dodecahedron"),
            backend=SimpleNamespace(name="openmm"),
        )

    def prepare(cfg, a, b, receptor, directory, box):
        calls.append("prepare")
        info = {
            "notes": [],
            "mapping_kartograf": NATIVE,
            "legs": {leg: {"mapping": KEPT} for leg in ("solvent", "complex")},
        }
        (directory / "prep").mkdir()
        (directory / "prep" / "prep.json").write_text(json.dumps(info))
        return info

    def build(cfg, folder, leg):
        calls.append(leg)
        return SimpleNamespace(
            hybrid=SimpleNamespace(system=SimpleNamespace(getNumParticles=lambda: 25))
        )

    def fake(module, **attrs):
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**attrs))

    fake("cufep.rbfe.config", RbfeConfig=SimpleNamespace(model_validate=config))
    fake("cufep.prep.ligand", load_ligands=load_ligands)
    fake("cufep.run", prepare_protein_and_settings=resolve)
    fake("cufep.rbfe.mapping", kartograf_mapping=lambda *args: NATIVE)
    fake("cufep.rbfe.prep", prepare_edge=prepare)
    fake("cufep.rbfe.leg", build_leg=build)
    fake("openff.units", unit=SimpleNamespace(elementary_charge=1))
    monkeypatch.setattr(cufep, "version", lambda _: "test")
    monkeypatch.setattr(cufep, "_probe", lambda system, smoke: [{"smoke": smoke}])
    root = tmp_path / "adapter"
    root.mkdir()
    protein = tmp_path / "input.pdb"
    protein.write_text("END\n")
    mols = {f"L{i}": ligand(s) for i, s in enumerate(("CCO", "CCN", "CCC", "CCCl"))}
    return cufep.Adapter(root, protein, mols), calls


def test_native_mismatch_fails_before_protein_preparation(native):
    adapter, calls = native
    with pytest.raises(ValueError, match="heavy-atom map"):
        adapter.prepare("001", "L0", "L1", {0: 0}, False)
    with pytest.raises(ValueError, match="unvalidated"):
        adapter.finalize([("001", "L0", "L1")])
    assert not calls and not (adapter.folder / "run.sh").exists()


def test_second_leg_failure_does_not_publish(native, monkeypatch):
    adapter, calls = native

    def probe(hybrid, smoke):
        if calls[-1] == "complex":
            raise ValueError("bad energy")

    monkeypatch.setattr(cufep, "_probe", probe)
    with pytest.raises(ValueError, match="bad energy"):
        adapter.prepare("001", "L0", "L1", REQUEST, True)
    assert not (adapter.folder / "001").exists()
    assert not (adapter.folder / "run.sh").exists()
    assert not adapter.prepared


def test_staged_pair_honors_umask_and_can_be_retried(native):
    adapter, calls = native
    sample = adapter.folder / "sample"
    sample.mkdir()
    staged = adapter.folder / "001"
    adapter.prepare("001", "L0", "L1", REQUEST, False)
    assert staged.stat().st_mode == sample.stat().st_mode
    adapter.discard("001")
    adapter.discard("001")
    adapter.discard("sample")
    assert not staged.exists() and sample.exists() and not adapter.prepared
    adapter.prepare("001", "L0", "L1", REQUEST, True)
    assert staged.exists() and adapter.prepared == {"001": ("L0", "L1")}
    assert calls.count("resolve") == 1


def test_component_launchers_are_portable_and_guard_native_prep(native, tmp_path):
    adapter, calls = native
    edges = [("001", "L0", "L1"), ("002", "L2", "L3")]
    for tag, a, b in edges:
        info = adapter.prepare(tag, a, b, REQUEST, True)
        assert info["all_atom_pairs"] == sorted(KEPT.items())
        assert info["demapped_hydrogens"] == [(4, 3)]
        assert info["legs"]["complex"]["endpoints"] == [{"smoke": True}]
        json.dumps(info, allow_nan=False)
    assert calls == ["resolve", "prepare", "solvent", "complex", "prepare", "solvent", "complex"]
    assert set(adapter.charges) == {"L0", "L1", "L2", "L3"}
    adapter.finalize(edges)
    moved = adapter.folder.rename(tmp_path / "another location")
    for k, (_, a, b) in enumerate(edges, start=1):
        cfg = json.loads((moved / f"component-{k:04d}.yaml").read_text())
        assert cfg["network"]["edges"] == [[a, b]]
        assert cfg["system"]["ligand_names"] == [a, b]
        assert (moved / cfg["system"]["ligands"]).exists()
        assert (moved / cfg["output"]["dir"] / "edges" / f"{a}~{b}" / "prep" / "prep.json").exists()

    executable = tmp_path / "cufep"
    executable.write_text('#!/bin/sh\necho "$@"\n')
    executable.chmod(0o755)
    env = dict(
        os.environ, PATH=f"{tmp_path}:{os.path.dirname(sys.executable)}:{os.environ['PATH']}"
    )
    job = subprocess.run([moved / "run.sh"], env=env, text=True, capture_output=True, check=True)
    assert job.stdout.splitlines() == [
        "rbfe run component-0001.yaml",
        "rbfe run component-0002.yaml",
    ]
    (moved / "runs/0002/edges/L2~L3/prep/prep.json").write_text("{}")
    failed = subprocess.run(
        [moved / "run.sh"], env=env, text=True, capture_output=True, check=False
    )
    assert failed.returncode != 0 and not failed.stdout
    assert "changed after validation" in failed.stderr


def test_probe_checks_lambda_zero_and_one_and_stops_on_nan(monkeypatch):
    calls = []
    core = {"lambda_sterics_core", "lambda_electrostatics_core"}

    class State:
        def __init__(self, lambda_hybrid):
            self.x = lambda_hybrid

        def as_parameters(self):
            return dict.fromkeys(core, self.x)

    class Context:
        def __init__(self, *args):
            self.values = {}

        def getParameters(self):
            return dict.fromkeys(core, 0)

        def setParameter(self, k, v):
            self.values[k] = v

        def setPositions(self, positions):
            self.energy = positions[self.values["lambda_sterics_core"]]

        def setVelocitiesToTemperature(self, *args):
            pass

        def getState(self, getEnergy):
            return SimpleNamespace(
                getPotentialEnergy=lambda: SimpleNamespace(value_in_unit=lambda u: self.energy)
            )

    mm = SimpleNamespace(
        Context=Context,
        Platform=SimpleNamespace(getPlatformByName=lambda _: None),
        LangevinMiddleIntegrator=lambda *args: SimpleNamespace(
            setRandomNumberSeed=lambda _: None, step=calls.append
        ),
        LocalEnergyMinimizer=SimpleNamespace(minimize=lambda *a, **k: None),
        unit=SimpleNamespace(kilojoule_per_mole=1),
    )
    monkeypatch.setitem(sys.modules, "openmm", mm)
    monkeypatch.setitem(sys.modules, "cufep.rbfe.states", SimpleNamespace(HybridState=State))
    hybrid = SimpleNamespace(system=object(), positions=[1.2, 3.4])
    out = cufep._probe(hybrid, True)
    assert [p["potential_kj_mol"] for p in out] == [1.2, 3.4] and calls == [10, 10]
    hybrid.positions[1] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        cufep._probe(hybrid, False)


@pytest.mark.skipif(
    os.environ.get("FASTMAPPER_TEST_CUFEP") != "1",
    reason="Set FASTMAPPER_TEST_CUFEP=1 in the cuFEP RBFE environment",
)
def test_native_cufep_both_legs(tmp_path):
    """Check an explicit F → H transformation and reuse of the validated end states."""
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.prep import prepared_edge
    from cufep.rbfe.run import edges_of, ligands_of

    protein = Chem.AddHs(Chem.MolFromSequence("AAA"))
    assert AllChem.EmbedMolecule(protein, randomSeed=733) == 0
    AllChem.MMFFOptimizeMolecule(protein)
    pdb = tmp_path / "tripeptide.pdb"
    Chem.MolToPDBFile(Chem.RemoveHs(protein), str(pdb), flavor=2)
    a = ligand("Fc1ccccc1")
    AllChem.MMFFOptimizeMolecule(a)
    xyz = a.GetConformer().GetPositions() + [0, 0, 8]
    a.GetConformer().SetPositions(xyz)
    b = Chem.Mol(a)
    b.GetAtomWithIdx(0).SetAtomicNum(1)
    Chem.SanitizeMol(b)
    xyz[0] += 0.2 * (xyz[1] - xyz[0])
    b.GetConformer().SetPositions(xyz)
    b = Chem.RenumberAtoms(b, [*range(1, b.GetNumAtoms()), 0])
    requested = {i: i - 1 for i in range(1, a.GetNumAtoms())}
    dest = tmp_path / "job"
    dest.mkdir()
    adapter = cufep.Adapter(dest, pdb, {"L1": a, "L2": b}, platform="cpu")
    result = adapter.prepare("00001", "L1", "L2", requested, True)
    for leg in ("solvent", "complex"):
        states = result["legs"][leg]["endpoints"]
        assert [x["lambda"] for x in states] == [0, 1]
        assert all(x["md_steps"] == 10 for x in states)
    adapter.finalize([("00001", "L1", "L2")])
    moved = dest.rename(tmp_path / "relocated")
    cfg = load_rbfe_config(moved / "component-0001.yaml")
    assert (cfg.backend.name, cfg.backend.platform) == ("openmm", "CPU")
    ligands = ligands_of(cfg)
    assert edges_of(cfg, ligands)[0] == [("L1", "L2")]
    path = moved / "runs/0001/edges/L1~L2"
    assert prepared_edge(cfg, *ligands, path, cfg.solvation.box_shape) is not None
