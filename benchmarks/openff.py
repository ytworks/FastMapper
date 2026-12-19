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

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolAlign

REVISION = "922df8e1c868f9597e8b562b92f463e83e3a45b7"
BASE = f"https://raw.githubusercontent.com/openforcefield/protein-ligand-benchmark/{REVISION}/data"
TARGETS = ("tyk2", "p38", "hif2a")


def read_sdf(path: Path) -> dict[str, Chem.Mol]:
    molecules = {}
    for index, mol in enumerate(Chem.SDMolSupplier(str(path), removeHs=True), 1):
        if mol is None or not mol.GetConformer().Is3D():
            raise ValueError(f"{path} record {index} is not a valid 3D molecule")
        name = mol.GetProp("_Name").strip()
        if not name or name in molecules:
            raise ValueError(f"{path} record {index} has a missing or duplicate ID")
        molecules[name] = mol
    if not molecules:
        raise ValueError(f"No SDF records in {path}")
    return molecules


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
            writer.writerow([name, Chem.MolToSmiles(mol)])
    return {"ligands": len(molecules), "reference": reference}


def score(folder: Path) -> dict:
    known = read_sdf(folder / "ligands.sdf")
    path = folder / "results" / "poses.sdf"
    poses = read_sdf(path) if path.exists() else {}
    if unknown := poses.keys() - known.keys():
        raise ValueError(f"Unexpected IDs in {path}: {sorted(unknown)}")
    del known[next(iter(known))]  # Exclude the pose supplied to the pipeline.
    missing, invalid, rmsds = [], [], []
    with (folder / "rmsd.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "status", "heavy_atom_rmsd_angstrom"])
        for name, original in known.items():
            if name not in poses:
                missing.append(name)
                writer.writerow([name, "missing", ""])
            elif Chem.MolToSmiles(poses[name]) != Chem.MolToSmiles(original):
                invalid.append(name)
                writer.writerow([name, "structure_mismatch", ""])
            else:
                # CalcRMS considers equivalent atom permutations in the original
                # receptor frame, without rigid alignment to the known position.
                rmsd = rdMolAlign.CalcRMS(poses[name], original)
                rmsds.append(rmsd)
                writer.writerow([name, "scored", rmsd])
    return {
        "nonreference": len(known),
        "scored": len(rmsds),
        "missing": missing,
        "structure_mismatch": invalid,
        "under_2_angstrom": sum(r < 2 for r in rmsds),
        "median_angstrom": median(rmsds) if rmsds else None,
    }


def mcs(folder: Path, repeats: int) -> dict:
    from fastmapper.mcs import Search

    with (folder / "ligands.csv").open(encoding="utf-8", newline="") as stream:
        mols = [Chem.MolFromSmiles(row["SMILES"]) for row in csv.DictReader(stream)]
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
                    "timeouts": sum(r.timeout for r in search.results.values()),
                    "empty": sum(not r.options for r in search.results.values()),
                    "retried": sum(r.retried for r in search.results.values()),
                }
            comparable = [
                (base, results["adaptive"][p])
                for p, base in results["unseeded"].items()
                if not base.timeout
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
