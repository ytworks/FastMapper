"""OpenFE 1.13.0 hybrid topology preparation using the supplied atom map."""

import hashlib
import json
import math
import os
import re
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem

from ..atoms import validate_roundtrip

_LEGS = ("solvent", "complex")
_VERSION = "1.13.0"
_CHECK = """python - <<'PY'
import hashlib, json, pathlib
for name, expected in json.loads(pathlib.Path("validated.json").read_text()).items():
    with open(name, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit(f"OpenFE input changed after validation: {name}")
PY
"""


def _receptor(source: Path, destination: Path):
    """Repair missing atoms, keeping the input receptor and its frame intact."""
    import openfe
    import openmm as mm
    from openmm import app
    from pdbfixer import PDBFixer

    platform = mm.Platform.getPlatformByName("CPU")
    fixer = PDBFixer(filename=str(source), platform=platform)
    fixer.findMissingResidues()
    lengths = [len(list(chain.residues())) for chain in fixer.topology.chains()]
    if any(0 < position < lengths[chain] for chain, position in fixer.missingResidues):
        raise ValueError("Missing internal receptor residues. Supply a completed receptor.")
    fixer.missingResidues = {}  # Do not model unresolved terminal sequence.
    fixer.findMissingAtoms()
    initial = fixer.topology.getNumAtoms()
    if fixer.missingAtoms or fixer.missingTerminals:
        fixer.addMissingAtoms(seed=42)
    repaired = fixer.topology.getNumAtoms()
    # Use local OpenMM hydrogen templates. PDBFixer may fetch nonstandard
    # residue definitions over the network when adding hydrogens.
    model = app.Modeller(fixer.topology, fixer.positions)
    model.addHydrogens(pH=7.4, platform=platform)
    with destination.open("w") as f:
        app.PDBFile.writeFile(model.topology, model.positions, f, keepIds=True)
    protein = openfe.ProteinComponent.from_pdb_file(str(destination))
    protein.validate()
    return protein, {
        "pH": 7.4,
        "added_heavy_atoms": repaired - initial,
        "added_hydrogens": model.topology.getNumAtoms() - repaired,
    }


def _verify_ligand(original, restored):
    validate_roundtrip(original, restored, engine="OpenFE", atol=1e-5)


def _charge(name, mol):
    import openfe
    from openfe.protocols.openmm_utils.charge_generation import assign_offmol_partial_charges
    from openff.units import unit

    source = Chem.Mol(mol)
    if any(a.GetNumImplicitHs() or a.GetNumExplicitHs() for a in source.GetAtoms()):
        raise ValueError("OpenFE requires explicit hydrogen atoms and coordinates")
    source.ClearProp("atom.dprop.PartialCharge")
    for atom in source.GetAtoms():
        atom.ClearProp("PartialCharge")
    off = openfe.SmallMoleculeComponent.from_rdkit(source, name=name).to_openff()
    _verify_ligand(source, off.to_rdkit())
    assign_offmol_partial_charges(
        off,
        overwrite=True,
        method="am1bcc",
        toolkit_backend="ambertools",
        generate_n_conformers=None,
        nagl_model=None,
    )
    q = np.asarray(off.partial_charges.m_as(unit.elementary_charge), dtype=float)
    if (
        q.shape != (source.GetNumAtoms(),)
        or not np.isfinite(q).all()
        or not q.any()
        or abs(float(q.sum()) - Chem.GetFormalCharge(source)) > 1e-4
    ):
        raise ValueError(f"Invalid AM1-BCC charge vector for {name}")
    # Retain original RDKit identity and explicit atom indices in both legs.
    for atom, value in zip(source.GetAtoms(), q):
        atom.SetDoubleProp("PartialCharge", float(value))
    Chem.CreateAtomDoublePropertyList(source, "PartialCharge")
    component = openfe.SmallMoleculeComponent.from_rdkit(source, name=name)
    return component, q.tolist()


def _native_mapping(factory, mol_a, mol_b, requested):
    """Recover ligand-local indices after OpenFE's native H constraint filtering."""

    def local_indices(topology, anchor, mol):
        residue = list(topology.atoms())[anchor].residue
        atoms = list(residue.atoms())
        if [a.element.atomic_number for a in atoms] != [a.GetAtomicNum() for a in mol.GetAtoms()]:
            raise ValueError("Unexpected atom order in OpenFE ligand topology")
        return {a.index: i for i, a in enumerate(atoms)}

    # OpenFE 1.13.0 exposes this map only on the setup unit's debug factory.
    # System indices include protein/solvent offsets that differ between A and B.
    core = factory._core_old_to_new_map
    if not core:
        raise ValueError("Missing OpenFE hybrid core")
    i, j = next(iter(core.items()))
    left = local_indices(factory._old_topology, i, mol_a)
    right = local_indices(factory._new_topology, j, mol_b)
    effective = {left[i]: right[j] for i, j in core.items()}
    if not effective.items() <= requested.items():
        raise ValueError("OpenFE introduced or reassigned mapped atoms")
    removed = requested.items() - effective.items()
    if any(
        mol_a.GetAtomWithIdx(i).GetAtomicNum() != 1 or mol_b.GetAtomWithIdx(j).GetAtomicNum() != 1
        for i, j in removed
    ):
        raise ValueError("OpenFE changed the heavy-atom map")
    return effective


def _probe(system, positions, smoke):
    """Check both endpoints of the actual hybrid system, optionally propagating MD."""
    import openmm as mm
    from openmm import unit

    def energy(ctx):
        state = ctx.getState(getEnergy=True)
        value = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if not math.isfinite(value):
            raise ValueError("Non-finite hybrid potential energy")
        return float(value)

    integrator = mm.LangevinMiddleIntegrator(298.15, 1.0, 0.001)
    integrator.setRandomNumberSeed(42)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CPU"))
    try:
        parameters = [p for p in context.getParameters() if p.startswith("lambda_")]
        if not {"lambda_sterics_core", "lambda_electrostatics_core"} <= set(parameters):
            raise ValueError("OpenFE hybrid system lacks expected lambda parameters")
        result = []
        for endpoint in (0, 1):
            for name in parameters:
                context.setParameter(name, endpoint)
            context.setPositions(positions)
            entry = {"lambda": endpoint, "potential_kj_mol": energy(context)}
            if smoke:
                mm.LocalEnergyMinimizer.minimize(context, maxIterations=100)
                context.setVelocitiesToTemperature(298.15, 42)
                integrator.step(10)
                entry.update(md_steps=10, final_potential_kj_mol=energy(context))
            result.append(entry)
        return result
    finally:
        del context


class Adapter:
    """Prepare standalone, validated quickrun inputs. No automatic network planning."""

    def __init__(
        self, folder: Path, protein: Path, ligands: dict[str, Chem.Mol], *, platform="cuda"
    ):
        self.platform = platform
        try:
            detected = version("openfe")
        except PackageNotFoundError as exc:
            raise RuntimeError(f"Install OpenFE {_VERSION} as described in docs/openfe.md") from exc
        if detected != _VERSION:
            raise RuntimeError(f"The native mapping audit requires OpenFE {_VERSION}")
        import openfe
        from openff.units import unit

        self.folder = folder
        self.ligands = ligands
        self.charges: dict[str, list[float]] = {}
        self.components = {}
        self.prepared = {}
        self.protein, self.repair = _receptor(protein, folder / "receptor.pdb")
        self.solvent = openfe.SolventComponent(ion_concentration=0.15 * unit.molar)

    def _component(self, name):
        if name not in self.components:
            self.components[name], self.charges[name] = _charge(name, self.ligands[name])
        return self.components[name]

    def _leg(self, path, leg, atom_map, smoke):
        import openfe
        from openfe.protocols.openmm_rfe import (
            HybridTopologySetupUnit,
            RelativeHybridTopologyProtocol,
        )
        from openff.units import unit

        shared = {"solvent": self.solvent}
        settings = RelativeHybridTopologyProtocol.default_settings()
        settings.engine_settings.compute_platform = self.platform
        # The pinned defaults include ff14SB, TIP3P, HBonds and 3 repeats.
        settings.forcefield_settings.small_molecule_forcefield = "openff-2.2.1"
        settings.thermo_settings.temperature = 298.15 * unit.kelvin
        settings.thermo_settings.pressure = 1.0 * unit.bar
        if leg == "complex":
            shared["protein"] = self.protein
        # Keep the shortest box dimension above twice the cutoff for small ligands too.
        settings.solvation_settings.solvent_padding = 1.5 * unit.nanometer
        a, b = atom_map.componentA, atom_map.componentB
        job = openfe.Transformation(
            stateA=openfe.ChemicalSystem({"ligand": a, **shared}),
            stateB=openfe.ChemicalSystem({"ligand": b, **shared}),
            protocol=RelativeHybridTopologyProtocol(settings),
            mapping=atom_map,
            name=f"rbfe_{a.name}_{leg}_{b.name}_{leg}",
            validate=True,
        )
        job.to_json(path)
        restored = openfe.Transformation.from_json(path)
        if restored.mapping.componentA_to_componentB != atom_map.componentA_to_componentB:
            raise ValueError("OpenFE JSON mapping round trip failed")
        for comp, name in (
            (restored.mapping.componentA, a.name),
            (restored.mapping.componentB, b.name),
        ):
            _verify_ligand(self.ligands[name], comp.to_rdkit())
            charges = comp.to_openff().partial_charges.m_as(unit.elementary_charge)
            if not np.allclose(charges, self.charges[name], rtol=0, atol=1e-7):
                raise ValueError(f"OpenFE JSON charges changed for {name}")
        # One setup per leg exercises force-field assignment and native mapping.
        dag = restored.create()
        setup = next(u for u in dag.protocol_units if isinstance(u, HybridTopologySetupUnit))
        with TemporaryDirectory(dir=path.parent) as tmp:
            data = setup.run(
                dry=True, verbose=False, scratch_basepath=Path(tmp), shared_basepath=Path(tmp)
            )
            effective = _native_mapping(
                data["hybrid_factory"],
                self.ligands[a.name],
                self.ligands[b.name],
                atom_map.componentA_to_componentB,
            )
            endpoints = _probe(data["hybrid_system"], data["hybrid_positions"], smoke)
            return effective, {
                "particles": data["hybrid_system"].getNumParticles(),
                "endpoints": endpoints,
            }

    def prepare(self, tag: str, name_a: str, name_b: str, mapping: dict[int, int], smoke: bool):
        import openfe

        if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", s) for s in (tag, name_a, name_b)):
            raise ValueError("Invalid OpenFE ligand name or pair tag")
        if name_a == name_b or tag in self.prepared or (self.folder / tag).exists():
            raise ValueError("Invalid or duplicate OpenFE pair tag")
        a, b = self._component(name_a), self._component(name_b)
        if a.total_charge != b.total_charge or len(set(mapping.values())) != len(mapping):
            raise ValueError("Expected an equal-charge pair and a one-to-one atom mapping")
        atom_map = openfe.LigandAtomMapping(a, b, componentA_to_componentB=mapping)
        legs = {}
        effective = None
        with TemporaryDirectory(dir=self.folder) as tmp:
            # Keep the private scratch directory private. The published
            # subdirectory should have the caller's normal mkdir permissions.
            edge_dir = Path(tmp) / tag
            edge_dir.mkdir()
            for leg in _LEGS:
                current, legs[leg] = self._leg(edge_dir / f"{leg}.json", leg, atom_map, smoke)
                if effective is not None and current != effective:
                    raise ValueError("OpenFE effective atom maps disagree between legs")
                effective = current
            edge_dir.rename(self.folder / tag)
        self.prepared[tag] = (name_a, name_b)
        return {
            "version": _VERSION,
            "receptor": self.repair,
            "heavy_mapping_exact": True,
            "native_mapping": sorted(mapping.items()),
            "all_atom_pairs": sorted(effective.items()),
            "demapped_hydrogens": sorted(mapping.items() - effective.items()),
            "legs": legs,
        }

    def discard(self, tag: str):
        """Remove only a staged pair owned by this adapter. Keep cached charges."""
        if tag in self.prepared:
            shutil.rmtree(self.folder / tag)
            del self.prepared[tag]

    def finalize(self, edges: list[tuple[str, str, str]]):
        """Only explicitly authorized, successfully prepared pairs get commands."""
        if not edges:
            return
        if len({frozenset((a, b)) for _, a, b in edges}) != len(edges) or any(
            self.prepared.get(tag) != (a, b)
            or any(not (self.folder / tag / f"{leg}.json").is_file() for leg in _LEGS)
            for tag, a, b in edges
        ):
            raise ValueError("Cannot launch an unvalidated or duplicate OpenFE transformation")
        jobs = [f"{tag}/{leg}" for tag, _, _ in edges for leg in _LEGS]
        checks = {}
        for job in jobs:
            with (self.folder / f"{job}.json").open("rb") as f:
                checks[f"{job}.json"] = hashlib.file_digest(f, "sha256").hexdigest()
        (self.folder / "validated.json").write_text(json.dumps(checks, indent=2) + "\n")
        jobs = " ".join(jobs)
        header = '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nset --\n'
        run = (
            _CHECK
            + f"""for job in {jobs}; do
    test ! -e "runs/$job"
    test -s "$job.json"
done
for job in {jobs}; do
    openfe quickrun "$job.json" -d "runs/$job" -o "runs/$job/result.json"
done
"""
        )
        analyze = f"""for job in {jobs}; do
    test -s "runs/$job/result.json"
    set -- "$@" "runs/$job/result.json"
done
openfe gather --report=ddg -o ddg.tsv "$@"
"""
        for name, body in (("run.sh", run), ("analyze.sh", analyze)):
            path = self.folder / name
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o755), "w") as f:
                f.write(header + body)
