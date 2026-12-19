"""Prepare and audit native cuFEP hybrid systems without replacing their metadata."""

import hashlib
import json
import math
import re
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np
from rdkit import Chem

from ..atoms import indexed_identity


def _config(protein, ligands, output, edges):
    return {
        "system": {
            "protein": str(protein),
            "ligands": str(ligands),
            "ligand_names": sorted({name for edge in edges for name in edge}),
        },
        "network": {"edges": edges},
        "mapping": {"allow_partial_fused_rings": False},
        "forcefield": {
            "protein": "amber14/protein.ff14SB.xml",
            "water": "amber14/tip3p.xml",
            "ligand": "openff-2.2.1",
            "ligand_charges": "am1bcc",
        },
        "thermodynamics": {
            "ph": 7.4,
            "temperature_K": 298.15,
            "pressure_bar": 1.0,
            "ionic_strength_M": 0.15,
        },
        "output": {"dir": str(output)},
    }


def _validate_ligand(original, restored):
    def labels(m):
        return [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge()) for a in m.GetAtoms()]

    if (
        labels(original) != labels(restored)
        or indexed_identity(original) != indexed_identity(restored)
        or not np.allclose(
            original.GetConformer().GetPositions(),
            restored.GetConformer().GetPositions(),
            atol=1e-4,  # SDF V2000 writes four decimal places in angstroms.
            rtol=0,
        )
    ):
        raise ValueError("cuFEP changed the ligand chemistry, atom order or coordinates")


def _heavy(a, b, mapping):
    if not mapping or len(set(mapping.values())) != len(mapping):
        raise ValueError("Expected a nonempty one-to-one cuFEP atom mapping")
    heavy = {}
    for i, j in mapping.items():
        if not (0 <= i < a.GetNumAtoms() and 0 <= j < b.GetNumAtoms()):
            raise ValueError("cuFEP atom mapping contains out-of-range indices")
        x, y = a.GetAtomWithIdx(i), b.GetAtomWithIdx(j)
        if x.GetAtomicNum() != y.GetAtomicNum() or x.GetIsotope() != y.GetIsotope():
            raise ValueError("cuFEP mapped different elements or isotopes")
        if x.GetAtomicNum() > 1:
            heavy[i] = j
        elif (
            x.GetDegree() != 1
            or y.GetDegree() != 1
            or mapping.get(x.GetNeighbors()[0].GetIdx()) != y.GetNeighbors()[0].GetIdx()
        ):
            raise ValueError("cuFEP mapped hydrogen atoms on incompatible parents")
    if not heavy:
        raise ValueError("cuFEP mapped no heavy atom")
    return heavy


def _check_mapping(a, b, requested, actual):
    """cuFEP selects its own map. Never silently substitute its heavy pairs."""
    if _heavy(a, b, requested) != _heavy(a, b, actual):
        raise ValueError("cuFEP Kartograf heavy-atom map differs from the FastMapper map")


def _effective(a, b, native, info):
    """Only deletion of H pairs is allowed by the native constrained-bond rule."""
    effective = None
    for leg in ("solvent", "complex"):
        kept = {int(i): j for i, j in info["legs"][leg]["mapping"].items()}
        _check_mapping(a, b, native, kept)
        if not kept.items() <= native.items():
            raise ValueError("cuFEP reassigned atom pairs during constraint filtering")
        if effective is not None and kept != effective:
            raise ValueError("cuFEP effective atom maps disagree between legs")
        effective = kept
    return effective


def _probe(hybrid, smoke):
    """Use cuFEP's native lambda functions, with REST2 unscaled at both endpoints."""
    import openmm as mm
    from cufep.rbfe.states import HybridState
    from openmm import unit

    def potential(ctx):
        state = ctx.getState(getEnergy=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if not math.isfinite(energy):
            raise ValueError("Non-finite cuFEP hybrid potential energy")
        return float(energy)

    integrator = mm.LangevinMiddleIntegrator(298.15, 1.0, 0.001)
    integrator.setRandomNumberSeed(42)
    context = mm.Context(hybrid.system, integrator, mm.Platform.getPlatformByName("CPU"))
    try:
        available = set(context.getParameters())
        if not {"lambda_sterics_core", "lambda_electrostatics_core"} <= available:
            raise ValueError("cuFEP hybrid system lacks expected lambda parameters")
        endpoints = []
        for x in (0, 1):
            values = HybridState(lambda_hybrid=x).as_parameters()
            for key in available & values.keys():
                context.setParameter(key, values[key])
            context.setPositions(hybrid.positions)
            entry = {"lambda": x, "potential_kj_mol": potential(context)}
            if smoke:
                mm.LocalEnergyMinimizer.minimize(context, maxIterations=100)
                context.setVelocitiesToTemperature(298.15, 42)
                integrator.step(10)
                entry.update(md_steps=10, final_potential_kj_mol=potential(context))
            endpoints.append(entry)
        return endpoints
    finally:
        del context


class Adapter:
    """Native preflight with reusable end states and one file per connected component."""

    def __init__(
        self, folder: Path, protein: Path, ligands: dict[str, Chem.Mol], *, platform="cuda"
    ):
        self.platform = platform
        try:
            self.version = version("cufep")
        except PackageNotFoundError as exc:
            raise RuntimeError("Install cuFEP and its RBFE environment (docs/cufep.md)") from exc
        self.folder = folder.resolve()
        self.protein = self.folder / "protein.pdb"
        if protein.resolve() != self.protein:
            shutil.copyfile(protein, self.protein)
        self.ligands = ligands
        self.charges: dict[str, list[float]] = {}
        self.prepared = {}
        self.records = {}
        self.loaded = {}
        self.receptor = None

    def _load(self, name):
        from cufep.prep.ligand import load_ligands

        if name not in self.loaded:
            mol = Chem.Mol(self.ligands[name])
            if Chem.GetFormalCharge(mol):
                raise ValueError(f"cuFEP requires a neutral ligand: {name}")
            if any(a.GetNumImplicitHs() or a.GetNumExplicitHs() for a in mol.GetAtoms()):
                raise ValueError(f"cuFEP requires explicit hydrogen atoms: {name}")
            mol.SetProp("_Name", name)
            with TemporaryDirectory(dir=self.folder) as tmp:
                path = Path(tmp) / "ligand.sdf"
                with Chem.SDWriter(str(path)) as writer:
                    writer.write(mol)
                (ligand,) = load_ligands(path)
                _validate_ligand(mol, ligand.to_rdkit())
                self.records[name] = path.read_bytes()
                self.loaded[name] = ligand
        return self.loaded[name]

    def _charge(self, ligand):
        from openff.units import unit

        q = np.asarray(ligand.offmol.partial_charges.m_as(unit.elementary_charge), dtype=float)
        if (
            q.shape != (ligand.n_atoms,)
            or not np.isfinite(q).all()
            or abs(q.sum()) > 1e-4
            or not np.allclose(q, self.charges.get(ligand.name, q), rtol=0, atol=1e-7)
        ):
            raise ValueError(f"Invalid or inconsistent cuFEP charges for {ligand.name}")
        self.charges[ligand.name] = q.tolist()

    def prepare(self, tag: str, name_a: str, name_b: str, mapping: dict[int, int], smoke: bool):
        from cufep.rbfe.config import RbfeConfig
        from cufep.rbfe.leg import build_leg
        from cufep.rbfe.mapping import kartograf_mapping
        from cufep.rbfe.prep import prepare_edge
        from cufep.run import prepare_protein_and_settings

        if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", s) for s in (tag, name_a, name_b)):
            raise ValueError("Invalid cuFEP ligand name or pair tag")
        if name_a == name_b or tag in self.prepared or (self.folder / tag).exists():
            raise ValueError("Invalid or duplicate cuFEP pair")
        a, b = self.ligands[name_a], self.ligands[name_b]
        left, right = self._load(name_a), self._load(name_b)
        config = _config(self.protein, self.folder / "ligands.sdf", self.folder, [(name_a, name_b)])
        if self.platform == "cpu":
            config["backend"] = {"name": "openmm", "platform": "CPU"}
        cfg = RbfeConfig.model_validate(config)
        # Avoid protein preparation, charges and solvation for incompatible pairs.
        native = kartograf_mapping(left, right, cfg.mapping.settings())
        _check_mapping(a, b, mapping, native)
        if self.receptor is None:
            self.receptor = prepare_protein_and_settings(cfg, self.protein)
        resolved, report, receptor = self.receptor
        with TemporaryDirectory(dir=self.folder) as tmp:
            edge_dir = Path(tmp)
            info = prepare_edge(
                resolved, left, right, receptor, edge_dir, resolved.solvation.box_shape
            )
            if {int(i): j for i, j in info["mapping_kartograf"].items()} != native:
                raise ValueError("cuFEP changed the Kartograf mapping during preparation")
            kept = _effective(a, b, native, info)
            self._charge(left)
            self._charge(right)
            legs = {}
            for leg in ("solvent", "complex"):
                hybrid = build_leg(resolved, edge_dir, leg).hybrid
                legs[leg] = {
                    "particles": hybrid.system.getNumParticles(),
                    "endpoints": _probe(hybrid, smoke),
                }
            edge_dir.rename(self.folder / tag)
        self.prepared[tag] = (name_a, name_b)
        return {
            "version": self.version,
            "heavy_mapping_exact": True,
            "native_mapping": sorted(native.items()),
            "all_atom_pairs": sorted(kept.items()),
            "demapped_hydrogens": sorted(native.items() - kept.items()),
            "hydrogen_changes": {
                "removed": sorted(mapping.items() - native.items()),
                "added": sorted(native.items() - mapping.items()),
            },
            "legs": legs,
            "notes": [*report.warnings, *info["notes"]],
        }

    def finalize(self, edges: list[tuple[str, str, str]]):
        """Publish only validated native preparations. cuFEP requires connected inputs."""
        if not edges:
            return
        graph = nx.Graph()
        for tag, a, b in edges:
            if self.prepared.get(tag) != (a, b) or graph.has_edge(a, b):
                raise ValueError("Cannot launch an unvalidated or duplicate cuFEP edge")
            if not (self.folder / tag / "prep" / "prep.json").is_file():
                raise ValueError(f"Missing cuFEP preparation for {tag}")
            graph.add_edge(a, b)
        sdf = self.folder / "ligands.sdf"
        sdf.write_bytes(b"".join(self.records[name] for name in sorted(graph)))
        header = '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\n'
        run = header + _CHECK
        analyze = header
        inputs = [self.protein, sdf]
        for num, nodes in enumerate(nx.connected_components(graph), 1):
            output = f"runs/{num:04d}"
            dest = self.folder / output / "edges"
            dest.mkdir(parents=True)
            pairs = []
            for tag, a, b in edges:
                if a in nodes:
                    pairs.append((a, b))
                    path = dest / f"{a}~{b}"
                    (self.folder / tag).rename(path)
                    inputs.extend(f for f in (path / "prep").iterdir() if f.is_file())
            config = _config(self.protein.name, sdf.name, output, pairs)
            config["solvation"] = {"box_shape": self.receptor[0].solvation.box_shape}
            config["backend"] = {
                "name": self.receptor[0].backend.name,
                "platform": self.platform.upper(),
            }
            path = self.folder / f"component-{num:04d}.yaml"
            # JSON is a YAML subset, preserving IDs that look numeric.
            path.write_text(json.dumps(config, indent=2) + "\n")
            inputs.append(path)
            run += f"cufep rbfe run {path.name}\n"
            analyze += f"cufep rbfe analyze {output}\n"
        checks = {}
        for path in sorted(inputs):
            with path.open("rb") as fh:
                checks[str(path.relative_to(self.folder))] = hashlib.file_digest(
                    fh, "sha256"
                ).hexdigest()
        (self.folder / "validated.json").write_text(json.dumps(checks, indent=2) + "\n")
        for name, body in (("run.sh", run), ("analyze.sh", analyze)):
            path = self.folder / name
            path.write_text(body)
            path.chmod(0o755)


# cuFEP would prepare an edge from scratch if its prep record disappeared.
_CHECK = """python - <<'PY'
import hashlib, json, pathlib
for name, expected in json.loads(pathlib.Path('validated.json').read_text()).items():
    with open(name, 'rb') as fh:
        if hashlib.file_digest(fh, 'sha256').hexdigest() != expected:
            raise SystemExit(f'cuFEP input changed after validation: {name}')
PY
"""
