"""Serialize atom indices relative to the all-atom SDF records we write."""

import csv
import json
import os
import stat
import warnings
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
from rdkit import Chem, rdBase

from . import __version__
from .atoms import full_molecule, identity, partition
from .inputs import Series
from .planner import Plan, Settings
from .pose import Pocket
from .receptor import WATER, pdb_records, zero_occupancy_warning


def _json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _sdf(path, records):
    with Chem.SDWriter(str(path)) as writer:
        writer.SetProps(["FastMapper_ID", "Eligible", "Clashes", "FormalCharge", "Intermediate"])
        for record in records:
            writer.write(record)


def check_destination(destination: Path):
    if destination.is_symlink() or destination.resolve() == Path.cwd().resolve():
        raise ValueError("Output cannot be a symlink or current directory")
    if destination.is_mount():
        raise ValueError("Output path is a mount point. Use a new subdirectory instead.")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Output path is not an empty directory: {destination}")


def export(
    destination: Path, series: Series, pocket: Pocket, cfg: Settings, result: Plan, *, receptor=None
):
    # Python callers may still pass the unaugmented input series.
    series = result.series
    check_destination(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".fastmapper-") as tmp:
        folder = Path(tmp) / "publish"
        folder.mkdir()
        if destination.exists():
            old = destination.stat()
            if folder.stat().st_gid != old.st_gid:
                os.chown(folder, -1, old.st_gid)
            folder.chmod(stat.S_IMODE(old.st_mode))
        _write(folder, series, pocket, cfg, result, receptor)
        check_destination(destination)
        folder.rename(destination)


def _cycle_checks(graph, ids, candidates):
    """Track atoms that survive every transformation in a fundamental cycle."""
    for cycle in nx.cycle_basis(graph):
        trace = None
        for i, j in zip(cycle, cycle[1:] + cycle[:1]):
            pairs = candidates[min(i, j), max(i, j)]["mapping"]
            mapping = dict(pairs) if i < j else {y: x for x, y in pairs}
            if trace is None:
                trace = mapping
            else:
                trace = {a: mapping[b] for a, b in trace.items() if b in mapping}
        yield {
            "ligands": [ids[i] for i in cycle],
            "retained_atoms": len(trace),
            "mismatches": [[a, b] for a, b in trace.items() if a != b],
        }


def _write(folder, series, pocket, cfg, result, receptor):
    (folder / "pairs").mkdir()
    ids = series.ids
    original = result.intermediates["original_count"]
    structures = {}
    ligands = []
    for i, name in enumerate(ids):
        info = result.metrics[i]
        charge = Chem.GetFormalCharge(series.mols[i])
        ligands.append(
            dict(
                id=name,
                charge=charge,
                smiles=identity(series.mols[i]),
                intermediate=i >= original,
                has_pose=i in result.poses,
                **info,
            )
        )
        if i in result.poses:
            pose = full_molecule(result.poses[i])
            pose.SetBoolProp("Intermediate", i >= original)
            pose.SetProp("_Name", name)
            pose.SetProp("FastMapper_ID", name)
            pose.SetBoolProp("Eligible", info["eligible"])
            pose.SetIntProp("FormalCharge", charge)
            pose.SetIntProp("Clashes", info["clashes"])
            structures[i] = pose
    _sdf(folder / "poses.sdf", structures.values())
    graph = nx.Graph()
    graph.add_nodes_from(range(len(ids)))
    graph.add_edges_from(result.selected)
    bridges = {tuple(sorted(p)) for p in nx.bridges(graph)}
    pair_ids = {p: f"{idx:05d}" for idx, p in enumerate(result.selected, 1)}
    for i, name in enumerate(ids):
        graph.nodes[i].update(
            ligand_id=name,
            intermediate=i >= original,
            charge=ligands[i]["charge"],
            eligible=result.metrics[i]["eligible"],
        )
    for pair, tag in pair_ids.items():
        graph.edges[pair].update(
            pair_id=tag, quality=result.candidates[pair]["quality"], bridge=pair in bridges
        )
    nx.write_graphml(graph, folder / "network.graphml")
    summary = {
        "version": __version__,
        "schema_version": 2,
        "intermediates": result.intermediates,
        "rdkit": rdBase.rdkitVersion,
        "settings": asdict(cfg),
        "reference": ids[series.ref],
        "aliases": series.aliases,
        "excluded_pdb_residues": pocket.excluded_residues,
        "connected": len(result.components) == 1,
        "components": [[ids[i] for i in group] for group in result.components],
        "isolates": [ids[i] for i in nx.isolates(graph)],
        "bridges": [pair_ids[p] for p in sorted(bridges)],
        "cycle_checks": list(_cycle_checks(graph, ids, result.candidates)),
        "stats": result.stats,
        "timings_seconds": result.times,
        "ligands": ligands,
    }
    _json(folder / "report.json", summary)
    with (folder / "intermediates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "smiles", "parents"])
        writer.writeheader()
        for row in result.intermediates["accepted"]:
            writer.writerow({**row, "parents": json.dumps(row["parents"], ensure_ascii=False)})
    fields = [
        "pair_id",
        "id_a",
        "id_b",
        "quality",
        "core_atoms",
        "changes",
        "coverage",
        "similarity",
        "rmsd",
        "max_distance",
        "method",
        "retried",
        "timeout",
        "any_timeout",
        "bridge",
        "reason",
    ]
    with (
        (folder / "candidates.csv").open("w", newline="", encoding="utf-8") as candidates,
        (folder / "pairs.csv").open("w", newline="", encoding="utf-8") as pairs,
    ):
        audit = csv.DictWriter(candidates, fieldnames=fields)
        chosen = csv.DictWriter(pairs, fieldnames=fields + ["sdf", "json"])
        audit.writeheader()
        chosen.writeheader()
        for i, j in sorted(result.candidates, key=lambda p: (pair_ids.get(p, "~"), p)):
            row = result.candidates[i, j].copy()
            mapping = row.pop("mapping", None)
            tag = pair_ids.get((i, j), "")
            row.update(pair_id=tag, id_a=ids[i], id_b=ids[j], bridge=(i, j) in bridges)
            if tag:
                row["reason"] = "selected"
            audit.writerow(row)
            if not tag:
                continue
            a, b = structures[i], structures[j]
            sdf = f"pairs/{tag}.sdf"
            data = f"pairs/{tag}.json"
            _sdf(folder / sdf, [a, b])
            _json(
                folder / data,
                {
                    **row,
                    "index_base": 0,
                    "schema_version": 2,
                    "atom_order": "SDF records A then B, heavy atoms first followed by explicit H",
                    **partition(a, b, mapping),
                    "formal_charge": Chem.GetFormalCharge(a),
                },
            )
            chosen.writerow(dict(row, sdf=sdf, json=data))
    if receptor is not None:
        _portable(folder, receptor, pocket, structures, result, pair_ids, cfg)


def _protein(path, target, excluded, excluded_keys=()):
    """Retain sequence and chain boundaries along with the selected atoms."""
    lines = []
    extras = set()
    waters = set()
    zero_occupancy = []
    previous = None
    for n, segment, rec, line, _, occupancy in pdb_records(path):
        if rec == "TER":
            if previous is None:
                continue  # A removed ligand or water may have had its own TER.
            previous = None
        elif rec in ("ATOM", "HETATM"):
            residue = line[17:27].strip()
            name = line[17:20].strip().upper()
            if name in WATER:
                waters.add(residue)
                continue
            if rec == "HETATM":
                if (segment, residue) in excluded_keys or (
                    not excluded_keys and residue in excluded
                ):
                    continue
                if name not in {"ACE", "NME", "NA", "K", "CL"}:
                    extras.add(residue)
            if occupancy == 0:
                zero_occupancy.append(
                    {
                        "input_line": n,
                        "segment": segment,
                        "residue": residue,
                        "atom": line[12:16].strip(),
                    }
                )
            # A completely removed chain between two chains with the same ID
            # must not cause them to be joined in the exported PDB.
            if previous is not None and previous[0] != segment and previous[1] == line[21]:
                lines.append("TER")
            previous = (segment, line[21])
        lines.append(line.rstrip())
    target.write_text("\n".join([*lines, "END", ""]), encoding="utf-8")
    if zero_occupancy:
        warnings.warn(zero_occupancy_warning(len(zero_occupancy)), RuntimeWarning, stacklevel=2)
    return {
        "zero_occupancy_atoms": zero_occupancy,
        "water_residues_removed": sorted(waters),
        "unsupported_heterogens": sorted(extras),
        "excluded_ligand_residues": list(excluded),
    }


def _portable(folder, receptor, pocket, structures, result, pair_ids, cfg):
    common = folder / "common"
    common.mkdir()
    ids = result.series.ids
    names = {i: f"L{i + 1:05d}" for i in sorted(structures) if result.metrics[i]["eligible"]}
    manifest = {
        "schema_version": 2,
        "units": "angstrom",
        "index_base": 0,
        "budget": result.stats["budget"],
        "excluded_inputs": [name for i, name in enumerate(ids) if i not in names],
        "settings": asdict(cfg),
        "protein": _protein(
            receptor, common / "protein.pdb", pocket.excluded_residues, pocket.excluded_keys
        ),
        "ligands": {},
        "edges": [],
        "alternatives": [],
    }
    records = []
    for i, key in names.items():
        mol = Chem.Mol(structures[i])
        mol.SetProp("_Name", key)
        records.append(mol)
        manifest["ligands"][key] = {
            "id": ids[i],
            "intermediate": mol.GetBoolProp("Intermediate"),
            "smiles": identity(result.series.mols[i]),
            "formal_charge": Chem.GetFormalCharge(mol),
            "undefined_stereo": i in result.series.undefined,
        }
    _sdf(common / "ligands.sdf", records)
    for (i, j), row in sorted(result.candidates.items()):
        if "quality" not in row:
            continue
        tag = pair_ids.get((i, j))
        edge = {
            "a": names[i],
            "b": names[j],
            "quality": row["quality"],
            "tag": tag,
            **partition(structures[i], structures[j], row["mapping"]),
        }
        if tag:
            manifest["edges"].append(edge)
        elif (
            i < result.intermediates["original_count"]
            and j < result.intermediates["original_count"]
        ):
            manifest["alternatives"].append(edge)
    manifest["edges"].sort(key=lambda e: e["tag"])
    manifest["sha256"] = {
        f: sha256((common / f).read_bytes()).hexdigest() for f in ["protein.pdb", "ligands.sdf"]
    }
    _json(common / "manifest.json", manifest)
