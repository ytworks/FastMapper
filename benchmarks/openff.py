"""Prepare OpenFF inputs, benchmark FastMapper's CPU searches, or score poses."""

import argparse
import csv
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolAlign

REVISION = "922df8e1c868f9597e8b562b92f463e83e3a45b7"
BASE = f"https://raw.githubusercontent.com/openforcefield/protein-ligand-benchmark/{REVISION}/data"
TARGETS = ("tyk2", "p38", "hif2a")


def read_sdf(path: Path, *, predictions=False) -> dict[str, Chem.Mol | None]:
    molecules = {}
    records = Chem.SDMolSupplier(str(path), removeHs=False)
    for index, mol in enumerate(records, 1):
        name = (
            records.GetItemText(index - 1).partition("\n")[0]
            if mol is None
            else mol.GetProp("_Name")
        ).strip()
        if mol is not None and (
            not mol.GetConformer().Is3D()
            or not np.isfinite(mol.GetConformer().GetPositions()).all()
        ):
            mol = None
        if not predictions and mol is None:
            raise ValueError(f"{path} record {index} is not a valid 3D molecule")
        if not name or name in molecules:
            raise ValueError(f"{path} record {index} has a missing or duplicate ID")
        molecules[name] = mol
    if not molecules:
        raise ValueError(f"No SDF records in {path}")
    return molecules


def _smiles(mol):
    # Retain isotopic H and those needed to specify stereo.
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def prepare(folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    for remote in ("02_ligands/ligands.sdf", "01_protein/crd/protein.pdb"):
        local = folder / Path(remote).name
        if not local.exists():
            with urlopen(f"{BASE}/{folder.name}/{remote}", timeout=60) as response:
                local.write_bytes(response.read())
    molecules = read_sdf(folder / "ligands.sdf")
    reference = next(iter(molecules))
    with Chem.SDWriter(str(folder / "reference.sdf")) as writer:
        writer.SetProps([])
        writer.write(molecules[reference])
    with (folder / "ligands.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "SMILES"])
        for name, mol in molecules.items():
            writer.writerow([name, _smiles(mol)])
    return {"ligands": len(molecules), "reference": reference}


def _flag(mol, key):
    return mol.HasProp(key) and mol.GetProp(key).strip().lower() in {"1", "true"}


def _intermediates(known, poses, report):
    """Only an audited, consistently labelled intermediate can add a new ID."""
    accepted = report.get("intermediates", {}).get("accepted", [])
    ids = {row["id"] for row in accepted}
    marked = {i for i, m in poses.items() if m is not None and _flag(m, "Intermediate")}
    declared = {row["id"] for row in report.get("ligands", []) if row.get("intermediate")}
    if len(accepted) != len(ids) or not (poses.keys() - known.keys() == ids == marked == declared):
        raise ValueError("Unexpected IDs or inconsistent intermediate declarations")
    for row in accepted:
        if _smiles(poses[row["id"]]) != row["smiles"]:
            raise ValueError(f"Structure mismatch for intermediate {row['id']}")
    return sorted(ids)


def score(folder: Path) -> dict:
    known = read_sdf(folder / "ligands.sdf")
    path = folder / "results" / "poses.sdf"
    poses = read_sdf(path, predictions=True) if path.exists() and path.stat().st_size else {}
    summary = path.with_name("report.json")
    report = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
    helpers = _intermediates(known, poses, report)
    rejected = {row["id"] for row in report.get("ligands", []) if row.get("eligible") is False}
    del known[next(iter(known))]  # Exclude the pose supplied to the pipeline.
    problems = {"missing": [], "invalid": [], "ineligible": [], "structure_mismatch": []}
    rmsds = []
    with (folder / "rmsd.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "status", "heavy_atom_rmsd_angstrom"])
        for name, original in known.items():
            mol = poses.get(name)
            if name not in poses:
                status = "missing"
            elif mol is None:
                status = "invalid"
            elif name in rejected or not _flag(mol, "Eligible"):
                status = "ineligible"
            elif _smiles(mol) != _smiles(original):
                status = "structure_mismatch"
            else:
                # Compare only heavy atoms in the receptor frame. CalcRMS
                # accounts for symmetry without superposing the ligands.
                rmsd = rdMolAlign.CalcRMS(Chem.RemoveAllHs(mol), Chem.RemoveAllHs(original))
                if np.isfinite(rmsd):
                    rmsds.append(rmsd)
                    writer.writerow([name, "scored", rmsd])
                    continue
                status = "invalid"
            problems[status].append(name)
            writer.writerow([name, status, ""])
    return {
        "nonreference": len(known),
        "scored": len(rmsds),
        "excluded_intermediates": helpers,
        **problems,
        "under_2_angstrom": sum(r < 2 for r in rmsds),
        "median_angstrom": median(rmsds) if rmsds else None,
    }


def mcs(folder: Path, repeats: int) -> dict:
    from fastmapper.atoms import heavy_view
    from fastmapper.mcs import Search

    # Use the same heavy graph and companion full ligand as the planner.
    # Do not import any pose coordinates, even for the reference.
    params = Chem.SmilesParserParams()
    params.removeHs = False
    with (folder / "ligands.csv").open(encoding="utf-8", newline="") as stream:
        mols = [
            heavy_view(Chem.MolFromSmiles(row["SMILES"], params)) for row in csv.DictReader(stream)
        ]
    pairs = list(combinations(range(len(mols)), 2))
    runs = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for _ in range(repeats):
            run = {}
            results = {}
            for mode in ("unseeded", "adaptive"):
                start = perf_counter()
                search = Search(mols, 1, pool, backend="cpu", mode=mode)
                search.evaluate(pairs)
                elapsed = perf_counter() - start
                results[mode] = search.results
                run[mode] = {
                    "seconds": elapsed,
                    "timeouts": sum(r.any_timeout for r in search.results.values()),
                    "adopted_timeouts": sum(
                        r.timeout and bool(r.options) for r in search.results.values()
                    ),
                    "empty": sum(not r.options for r in search.results.values()),
                    "retried": sum(r.retried for r in search.results.values()),
                }
            comparable = [
                (base, results["adaptive"][p])
                for p, base in results["unseeded"].items()
                if not base.any_timeout
            ]
            run["unseeded_completed"] = len(comparable)
            run["same_size"] = sum(a.size == b.size for a, b in comparable)
            run["adaptive_larger"] = sum(b.size > a.size for a, b in comparable)
            run["adaptive_smaller"] = sum(b.size < a.size for a, b in comparable)
            run["same_options"] = sum(a.options == b.options for a, b in comparable)
            run["both_empty"] = sum(not a.options and not b.options for a, b in comparable)
            runs.append(run)
    return {
        "pairs": len(pairs),
        "median_seconds": {
            mode: median(run[mode]["seconds"] for run in runs) for mode in ("unseeded", "adaptive")
        },
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "score", "mcs"):
        subparser = commands.add_parser(command)
        subparser.add_argument("directory", type=Path)
        if command == "mcs":
            subparser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.command == "mcs" and args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps({"python": platform.python_version(), "rdkit": rdBase.rdkitVersion}))
    for target in TARGETS:
        folder = args.directory / target
        if args.command == "mcs":
            metrics = mcs(folder, args.repeats)
        elif args.command == "score":
            metrics = score(folder)
        else:
            metrics = prepare(folder)
        print(json.dumps({"target": target, **metrics}), flush=True)


if __name__ == "__main__":
    main()
