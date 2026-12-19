"""Serialize atom indices relative to the heavy-atom SDF records we write."""

import csv
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
from rdkit import Chem, rdBase

from . import __version__
from .inputs import Series
from .planner import Plan, Settings
from .pose import Pocket


def _json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _sdf(path, records):
    with Chem.SDWriter(str(path)) as writer:
        writer.SetProps(["FastMapper_ID", "Eligible", "Clashes", "FormalCharge"])
        for record in records:
            writer.write(record)


def check_destination(destination: Path):
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Output path is not an empty directory: {destination}")


def export(destination: Path, series: Series, pocket: Pocket, cfg: Settings, result: Plan):
    check_destination(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".fastmapper-") as tmp:
        folder = Path(tmp)
        _write(folder, series, pocket, cfg, result)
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


def _write(folder, series, pocket, cfg, result):
    (folder / "pairs").mkdir()
    ids = series.ids
    structures = {}
    ligands = []
    for i, name in enumerate(ids):
        info = result.metrics[i]
        charge = Chem.GetFormalCharge(series.mols[i])
        ligands.append(
            dict(
                id=name,
                charge=charge,
                smiles=Chem.MolToSmiles(series.mols[i]),
                has_pose=i in result.poses,
                **info,
            )
        )
        if i in result.poses:
            pose = Chem.Mol(result.poses[i])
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
            ligand_id=name, charge=ligands[i]["charge"], eligible=result.metrics[i]["eligible"]
        )
    for pair, tag in pair_ids.items():
        graph.edges[pair].update(
            pair_id=tag, quality=result.candidates[pair]["quality"], bridge=pair in bridges
        )
    nx.write_graphml(graph, folder / "network.graphml")
    summary = {
        "version": __version__,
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
            left, right = zip(*mapping)
            a, b = structures[i], structures[j]
            sdf = f"pairs/{tag}.sdf"
            data = f"pairs/{tag}.json"
            _sdf(folder / sdf, [a, b])
            _json(
                folder / data,
                {
                    **row,
                    "index_base": 0,
                    "atom_order": "SDF heavy atoms, records A then B",
                    "atom_pairs": mapping,
                    "unmapped_a": sorted(set(range(a.GetNumAtoms())) - set(left)),
                    "unmapped_b": sorted(set(range(b.GetNumAtoms())) - set(right)),
                    "formal_charge": Chem.GetFormalCharge(a),
                },
            )
            chosen.writerow(dict(row, sdf=sdf, json=data))
