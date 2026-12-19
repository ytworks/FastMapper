"""Validate a portable all-atom plan, then prepare engine-specific hybrid systems."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np
from rdkit import Chem

from .atoms import heavy_view, identity, indexed_identity
from .mcs import Graph, _strict_components
from .output import _json, check_destination
from .publication import digest, engine_lock, recover_charges, share_charges
from .receptor import check_receptor


def _mapping(edge, a, b, *, provisional=False):
    """Check the two partitions and the heavy-atom projection after SDF reload."""
    if Chem.GetFormalCharge(a) != Chem.GetFormalCharge(b):
        raise ValueError("Pair changes net charge")
    for prefix, count in (("", Chem.Mol.GetNumHeavyAtoms), ("all_", Chem.Mol.GetNumAtoms)):
        pairs = edge[prefix + "atom_pairs"]
        for k, (suffix, m) in enumerate((("a", a), ("b", b))):
            indices = [p[k] for p in pairs] + edge[prefix + "unmapped_" + suffix]
            if sorted(indices) != list(range(count(m))) or any(type(i) is not int for i in indices):
                raise ValueError("Non-injective or incomplete atom partition")
    heavy = dict(edge["atom_pairs"])
    full = dict(edge["all_atom_pairs"])
    if not heavy.items() <= full.items():
        raise ValueError("Heavy and all-atom maps disagree")
    for i, j in full.items():
        if i in heavy:
            continue
        u, v = a.GetAtomWithIdx(i), b.GetAtomWithIdx(j)
        if (
            u.GetAtomicNum() != 1
            or v.GetAtomicNum() != 1
            or u.GetIsotope() != v.GetIsotope()
            or u.GetDegree() != 1
            or v.GetDegree() != 1
            or heavy.get(u.GetNeighbors()[0].GetIdx()) != v.GetNeighbors()[0].GetIdx()
        ):
            raise ValueError("Invalid mapped hydrogen or parent")
    if tuple(sorted(heavy.items())) not in _strict_components(
        Graph(heavy_view(a)), Graph(heavy_view(b)), heavy.copy(), check_stereo=not provisional
    ):
        raise ValueError("Chemically invalid or disconnected heavy-atom map")
    return full


def _matches_ligand(mol, info):
    if not info["undefined_stereo"]:
        return identity(mol) == info["smiles"]
    # A 3D reader can assign configurations that were left open in the input.
    # Check the complete graph including H and every stereo constraint that
    # was actually specified, without promoting the provisional pose.
    params = Chem.SmilesParserParams()
    params.removeHs = False
    declared = Chem.MolFromSmiles(info["smiles"], params)
    if declared is None:
        return False
    declared = Chem.AddHs(declared)
    if not mol.HasSubstructMatch(declared, useChirality=True):
        return False
    # An unspecified isotope in a substructure query can match a labeled
    # atom. Compare the entire graph with only stereo removed, including H.
    actual = Chem.Mol(mol)
    for graph in (actual, declared):
        Chem.RemoveStereochemistry(graph)
    return Chem.MolToSmiles(actual) == Chem.MolToSmiles(declared)


def load_bundle(root):
    common = root / "common"
    data = json.loads((common / "manifest.json").read_text(encoding="utf-8"))
    if data["schema_version"] != 2 or data["index_base"] != 0 or data["units"] != "angstrom":
        raise ValueError("Expected FastMapper schema 2 in angstroms with zero-based indices")
    for f in ("protein.pdb", "ligands.sdf"):
        if sha256((common / f).read_bytes()).hexdigest() != data["sha256"][f]:
            raise ValueError(f"Input checksum mismatch for {f}")
    if not data["edges"] or len(data["edges"]) > data["budget"]:
        raise ValueError("No selected edges or invalid pair budget")
    if data["protein"]["unsupported_heterogens"]:
        raise ValueError(
            f"Unsupported receptor heterogens {data['protein']['unsupported_heterogens']}"
        )
    mols = {}
    for m in Chem.SDMolSupplier(str(common / "ligands.sdf"), removeHs=False):
        if m is None or not m.GetNumConformers() or not m.GetConformer().Is3D():
            raise ValueError("Unreadable 3D ligand")
        label = m.GetProp("_Name")
        if not re.fullmatch(r"L[0-9]{5,}", label) or label in mols:
            raise ValueError("Invalid or duplicate ligand key")
        info = data["ligands"][label]
        if (
            m.GetProp("FastMapper_ID") != info["id"]
            or Chem.GetFormalCharge(m) != info["formal_charge"]
            or not _matches_ligand(m, info)
            or not np.isfinite(m.GetConformer().GetPositions()).all()
            or any(
                atom.GetNumImplicitHs()
                or atom.GetNumExplicitHs()
                or ((atom.GetAtomicNum() == 1) != (atom.GetIdx() >= m.GetNumHeavyAtoms()))
                for atom in m.GetAtoms()
            )
        ):
            raise ValueError(
                f"{label} has invalid identity, coordinates or hydrogen representation"
            )
        mols[label] = m
    if mols.keys() != data["ligands"].keys():
        raise ValueError("Ligand manifest and SDF disagree")
    seen, tags = set(), set()
    for edge in data["edges"] + data["alternatives"]:
        a, b = edge["a"], edge["b"]
        key = frozenset((a, b))
        tag = edge["tag"]
        if len(key) != 2 or key in seen or not 0 < edge["quality"] <= 1:
            raise ValueError("Invalid or duplicate transformation")
        seen.add(key)
        if tag is None and any(data["ligands"][i]["intermediate"] for i in key):
            raise ValueError("Only original ligands may appear in alternatives")
        if tag is not None:
            if not re.fullmatch(r"[0-9]{5,}", tag) or tag in tags:
                raise ValueError("Invalid or duplicate tag")
            tags.add(tag)
            pair = list(Chem.SDMolSupplier(str(root / "pairs" / f"{tag}.sdf"), removeHs=False))
            if len(pair) != 2 or any(
                actual is None
                or actual.GetProp("_Name") != data["ligands"][label]["id"]
                or indexed_identity(actual) != indexed_identity(mols[label])
                or not actual.GetConformer().Is3D()
                or not np.array_equal(
                    actual.GetConformer().GetPositions(), mols[label].GetConformer().GetPositions()
                )
                for actual, label in zip(pair, (a, b))
            ):
                raise ValueError(f"Pair {tag} SDF and common ligand poses disagree")
            record = json.loads((root / "pairs" / f"{tag}.json").read_text(encoding="utf-8"))
            if (record["id_a"], record["id_b"]) != (
                data["ligands"][a]["id"],
                data["ligands"][b]["id"],
            ) or any(
                record[k] != edge[k]
                for k in (
                    "all_atom_pairs",
                    "atom_pairs",
                    "unmapped_a",
                    "unmapped_b",
                    "all_unmapped_a",
                    "all_unmapped_b",
                )
            ):
                raise ValueError(f"Pair {tag} and manifest disagree")
        # The native gate rejects these edges individually, including alternatives.
        provisional = any(data["ligands"][i]["undefined_stereo"] for i in key)
        _mapping(edge, mols[a], mols[b], provisional=provisional)
    if len(tags) != len(data["edges"]) or any(e["tag"] is None for e in data["edges"]):
        raise ValueError("Missing selected tag or tagged alternate")
    return data, mols


def _validated(edge, result, mols, charges, smoke=False):
    if set(result["legs"]) != {"complex", "solvent"}:
        raise ValueError("Missing complex or solvent preflight")
    for leg in result["legs"].values():
        endpoints = leg["endpoints"]
        if [x["lambda"] for x in endpoints] != [0, 1] or not all(
            np.isfinite(x["potential_kj_mol"]) for x in endpoints
        ):
            raise ValueError("Incomplete or nonfinite endpoint energies")
        if smoke and not all(
            x.get("md_steps", 0) > 0 and np.isfinite(x["final_potential_kj_mol"]) for x in endpoints
        ):
            raise ValueError("Missing or nonfinite smoke-test energies")
    heavy = dict(edge["atom_pairs"])
    actual = dict(result["all_atom_pairs"])
    a, b = mols[edge["a"]], mols[edge["b"]]
    if len(actual) != len(result["all_atom_pairs"]) or len(set(actual.values())) != len(actual):
        raise ValueError("Non-injective engine mapping")
    if {
        i: j for i, j in actual.items() if i < a.GetNumHeavyAtoms() or j < b.GetNumHeavyAtoms()
    } != heavy:
        raise ValueError("Engine heavy mapping differs from FastMapper")
    for i, j in actual.items():
        if not 0 <= i < a.GetNumAtoms() or not 0 <= j < b.GetNumAtoms():
            raise ValueError("Out-of-range engine mapping")
        if i not in heavy:
            u, v = a.GetAtomWithIdx(i), b.GetAtomWithIdx(j)
            if (
                u.GetIsotope() != v.GetIsotope()
                or heavy.get(u.GetNeighbors()[0].GetIdx()) != v.GetNeighbors()[0].GetIdx()
            ):
                raise ValueError("Inconsistent effective hydrogen mapping")
    for name in [edge["a"], edge["b"]]:
        q = np.asarray(charges[name], float)
        if (
            q.shape != (mols[name].GetNumAtoms(),)
            or not np.isfinite(q).all()
            or abs(q.sum() - Chem.GetFormalCharge(mols[name])) > 1e-4
        ):
            raise ValueError("Invalid engine charges")
    json.dumps(result, allow_nan=False)


def _prepare(folder, protein, manifest, mols, adapter_class, smoke, platform):
    metadata = manifest["ligands"]
    helpers = {k for k, v in metadata.items() if v["intermediate"]}
    native = adapter_class(folder, protein, mols, platform=platform)
    passed = {}
    tested = set()
    failed = []
    pruned = []
    graph = nx.Graph()
    graph.add_nodes_from(sorted(mols.keys() - helpers))

    def category(edge):
        return "intermediate" if edge["a"] in helpers or edge["b"] in helpers else "original"

    def try_pair(edge, tag):
        a, b = edge["a"], edge["b"]
        run_md = smoke and category(edge) not in tested
        try:
            if metadata[a]["undefined_stereo"] or metadata[b]["undefined_stereo"]:
                raise ValueError("Undefined stereochemistry")
            result = native.prepare(tag, a, b, dict(edge["all_atom_pairs"]), run_md)
            _validated(edge, result, mols, native.charges, run_md)
        except (ImportError, OSError, MemoryError):
            # Missing dependencies, filesystem and resource errors affect the whole run.
            raise
        except Exception as error:  # noqa: BLE001
            # External engines expose different setup exception types.
            native.discard(tag)
            failed.append({"tag": tag, "a": a, "b": b, "error": f"{type(error).__name__}: {error}"})
            return
        if run_md:
            tested.add(category(edge))
        passed[tag] = {"tag": tag, "a": a, "b": b, "smoke": run_md, "result": result}
        graph.add_edge(a, b, tag=tag)

    for edge in manifest["edges"]:
        try_pair(edge, edge["tag"])

    while True:
        # A failed leg can leave a whole chain of dangling helper edges.
        while leaves := [i for i in graph if i in helpers and graph.degree(i) < 2]:
            for i in leaves:
                for _, _, tag in graph.edges(i, data="tag"):
                    native.discard(tag)
                    del passed[tag]
                    pruned.append(tag)
                graph.remove_node(i)
        tested = {category(r) for r in passed.values() if r["smoke"]}
        if not smoke:
            break
        # Rebuild only if the representative was pruned. A failed retry can
        # break another path, so prune again before picking its replacement.
        retry = next(
            (e for e in manifest["edges"] if e["tag"] in passed and category(e) not in tested),
            None,
        )
        if retry is None:
            break
        tag = retry["tag"]
        native.discard(tag)
        del passed[tag]
        graph.remove_edge(retry["a"], retry["b"])
        try_pair(retry, tag)

    limit = min(len(manifest["edges"]), manifest["budget"])
    if len(passed) < limit:
        alternatives = sorted(
            manifest["alternatives"], key=lambda e: (-e["quality"], e["a"], e["b"])
        )
        attempted = set()
        for bridge_first in (True, False):
            for i, e in enumerate(alternatives, 1):
                if len(passed) >= limit:
                    break
                if i in attempted or (bridge_first and nx.has_path(graph, e["a"], e["b"])):
                    continue
                attempted.add(i)
                try_pair(e, f"R{i:05d}")
    prepared = [passed[tag] for tag in sorted(passed)]
    if prepared:
        native.finalize([(r["tag"], r["a"], r["b"]) for r in prepared])
        charges = {i: native.charges[i] for i, d in sorted(graph.degree) if d}
        _json(
            folder / "charges.json",
            {"method": "AM1-BCC", "units": "elementary_charge", "charges": charges},
        )
    components = sorted(sorted(group) for group in nx.connected_components(graph))
    excluded = manifest.get("excluded_inputs", [])
    return {
        "prepared": prepared,
        "failed": failed,
        "pruned": pruned,
        "components": components,
        "smoke_tested": sorted({category(r) for r in prepared if r["smoke"]}),
        "budget": manifest["budget"],
        "connected": bool(prepared) and len(components) == 1 and not excluded,
        "excluded_inputs": excluded,
        "input_sha256": manifest["sha256"],
    }


def prepare(root, engine, smoke=True, adapter_class=None, *, platform="cuda"):
    """Publish a complete preflight inventory with launchers for approved jobs only."""
    root = Path(root).resolve()
    if engine not in {"openfe", "cufep"}:
        raise ValueError("Unknown engine")
    if platform not in {"cuda", "cpu"}:
        raise ValueError("Unknown production platform")
    with engine_lock(root, engine):
        return _publish(root, engine, smoke, adapter_class, platform)


def _check_environment(engine):
    # Both native workflows use AmberTools AM1-BCC and generate CLI launchers.
    missing = [name for name in ("sqm", "antechamber", engine) if not shutil.which(name)]
    if missing:
        raise RuntimeError(f"Missing executable(s) on PATH for {engine}: {', '.join(missing)}")
    for name in ("openmm", "openff.toolkit", "pdbfixer", engine):
        import_module(name)
    if engine == "cufep":
        for name in ("kartograf", "lomap", "cufep.rbfe.prep"):
            import_module(name)


def _publish(root, engine, smoke, adapter_class, platform):
    target = root / engine
    common = root / "common"
    charge_path = common / "charges"
    charge_file = charge_path / f"{engine}.json"
    if common.is_symlink() or charge_path.is_symlink() or charge_file.is_symlink():
        raise ValueError(f"Cannot publish charges through a symlink: {charge_file}")
    if target.is_symlink():
        raise ValueError(f"Cannot publish through a symlink: {target}")
    manifest_hash = digest(common / "manifest.json")
    manifest, mols = load_bundle(root)
    if manifest_hash != digest(common / "manifest.json"):
        raise ValueError("Input changed during validation")
    if target.is_dir() and not charge_file.exists():
        recovered = recover_charges(target, charge_file, manifest, platform, smoke)
        if recovered is not None:
            print(
                f"{engine}: restored missing shared charges from validated bundle", file=sys.stderr
            )
            return recovered
    check_destination(target)
    if charge_file.exists():
        raise FileExistsError(f"Cannot overwrite existing charges at {charge_file}")
    if charge_path.exists() and not charge_path.is_dir():
        raise ValueError(f"Expected a directory at {charge_path}")
    receptor = None
    if adapter_class is None:
        _check_environment(engine)
        receptor = check_receptor(common / "protein.pdb")
        for warning in receptor["warnings"]:
            print(f"{engine} receptor warning: {warning}", file=sys.stderr)
        adapter_class = import_module(f".engines.{engine}", __package__).Adapter
    with TemporaryDirectory(dir=root, prefix=f".{engine}-") as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        report = _prepare(
            folder, common / "protein.pdb", manifest, mols, adapter_class, smoke, platform
        )
        report.update(
            engine=engine,
            production_platform=platform,
            smoke_requested=smoke,
            manifest_sha256=manifest_hash,
            receptor=receptor,
        )
        if manifest_hash != digest(common / "manifest.json") or any(
            digest(common / name) != manifest["sha256"][name]
            for name in ("protein.pdb", "ligands.sdf")
        ):
            raise ValueError("Input changed during preparation")
        if report["prepared"]:
            report["charges_sha256"] = digest(folder / "charges.json")
        else:
            # Keep only diagnostics when all edges failed chemical or system checks.
            folder = Path(tmp) / "diagnostics"
            folder.mkdir()
        _json(folder / "report.json", report)
        check_destination(target)
        folder.rename(target)
        if report["prepared"]:
            # A crash from here on can be repaired without rebuilding any system.
            share_charges(target / "charges.json", charge_file)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fastmapper-fep")
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--input", type=Path, required=True, help="FastMapper results directory")
    parser.add_argument("--engine", choices=["both", "openfe", "cufep"], default="both")
    parser.add_argument(
        "--platform",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Production OpenMM platform (default cuda). Preflight always runs on CPU.",
    )
    parser.add_argument("--preflight", choices=["all"], default="all")
    parser.add_argument(
        "--smoke-test", choices=["representative", "none"], default="representative"
    )
    args = parser.parse_args(argv)
    codes = []
    for engine in ["openfe", "cufep"] if args.engine == "both" else [args.engine]:
        try:
            interpreter = os.getenv(f"FASTMAPPER_{engine.upper()}_PYTHON")
            if interpreter and Path(interpreter).absolute() != Path(sys.executable).absolute():
                env = os.environ.copy()
                env.pop(f"FASTMAPPER_{engine.upper()}_PYTHON")
                bindir = Path(interpreter).absolute().parent
                env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
                if (bindir / "sqm").exists():
                    env["AMBERHOME"] = str(bindir.parent)
                if (bindir.parent / "conda-meta").is_dir():
                    env["CONDA_PREFIX"] = str(bindir.parent)
                child = subprocess.run(
                    [
                        interpreter,
                        "-m",
                        "fastmapper.fep",
                        "prepare",
                        "--input",
                        str(args.input),
                        "--engine",
                        engine,
                        "--platform",
                        args.platform,
                        "--smoke-test",
                        args.smoke_test,
                    ],
                    env=env,
                    check=False,
                )
                codes.append(child.returncode)
                continue
            report = prepare(
                args.input, engine, args.smoke_test == "representative", platform=args.platform
            )
            print(
                f"{engine}  {len(report['prepared'])} prepared, {len(report['failed'])} rejected, "
                f"{len(report['components'])} component(s)"
            )
            codes.append(
                0 if report["connected"] and report["prepared"] and not report["failed"] else 3
            )
        except (
            ImportError,
            MemoryError,
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            IndexError,
        ) as e:
            print(f"fastmapper-fep ({engine}): {type(e).__name__}: {e}", file=sys.stderr)
            codes.append(2)
    return 2 if any(c not in (0, 3) for c in codes) else max(codes)


if __name__ == "__main__":
    raise SystemExit(main())
