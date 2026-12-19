"""Command line interface for FastMapper."""

import argparse
import csv
import sys
from pathlib import Path

from . import __version__
from .inputs import read_series
from .output import check_destination, export
from .planner import Settings, plan
from .pose import read_pocket


def parser():
    p = argparse.ArgumentParser(
        prog="fastmapper",
        description="Prepare a sparse RBFE network and paired poses.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--csv", required=True, type=Path, help="UTF-8 CSV with ID,SMILES first")
    p.add_argument("--reference", required=True, type=Path, help="one 3D SDF in the receptor frame")
    p.add_argument("--reference-id", help="check reference against this CSV ID")
    p.add_argument("--pdb", required=True, type=Path, help="receptor PDB")
    p.add_argument("--out", required=True, type=Path, help="new or empty output directory")
    p.add_argument("--backend", choices=["cpu", "gpu"], default="cpu", help="MCS backend")
    p.add_argument(
        "--workers", type=int, default=4, help="CPU worker threads (Python Settings defaults to 1)"
    )
    p.add_argument("--timeout", type=int, default=1, help="seconds per MCS attempt")
    p.add_argument(
        "--gpu-batch-timeout",
        type=float,
        default=60,
        help="wall-clock seconds per GPU batch before switching to CPU",
    )
    p.add_argument(
        "--neighbors", type=int, default=8, help="initial same-charge neighbors per ligand"
    )
    p.add_argument(
        "--rounds", type=int, default=3, help="rounds to recover poses or bridge components"
    )
    p.add_argument("--conformers", type=int, default=8, help="conformers per pose attempt")
    p.add_argument("--seed", type=int, default=42, help="base RDKit random seed")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--budget", type=int, help="maximum number of transformations")
    budget.add_argument(
        "--tree-only", action="store_true", help="minimum spanning forest size, no cycles"
    )
    p.add_argument("--min-core", type=int, default=5, help="minimum common heavy atoms")
    p.add_argument(
        "--min-fraction", type=float, default=0.55, help="mapped fraction of larger ligand"
    )
    p.add_argument("--max-changes", type=int, default=12, help="total unmapped heavy atoms")
    p.add_argument("--max-rmsd", type=float, default=1.2, help="maximum core RMSD (angstrom)")
    p.add_argument(
        "--max-distance", type=float, default=2.5, help="maximum mapped atom distance (angstrom)"
    )
    p.add_argument("--max-clashes", type=int, default=0, help="maximum severe receptor overlaps")
    p.add_argument(
        "--allow-undefined-stereo",
        action="store_true",
        help="allow provisional stereoisomers in the network",
    )
    p.add_argument(
        "--intermediates",
        choices=("off", "bridge", "auto"),
        default="auto",
        help="connect components, then in auto mode improve difficult edges",
    )
    p.add_argument("--max-intermediates-per-path", type=int, choices=(1, 2), default=2)
    p.add_argument(
        "--hard-quality", type=float, default=0.45, help="consider replacing worse edges"
    )
    p.add_argument(
        "--min-improvement",
        type=float,
        default=0.10,
        help="minimum bottleneck gain per intermediate",
    )
    return p


def main(argv=None):
    args = vars(parser().parse_args(argv))
    path, ref, ref_id, pdb, out = (
        args.pop(k) for k in ("csv", "reference", "reference_id", "pdb", "out")
    )
    try:
        cfg = Settings(**args)
        check_destination(out)
        series = read_series(path, ref, ref_id)
        for i, notes in series.stereo_notes.items():
            if sites := notes.get("stereo_from_3d"):
                print(
                    f"{series.ids[i]}: inferred stereo from 3D at {', '.join(sites)}. "
                    "Verify the reference SDF marked as either.",
                    file=sys.stderr,
                )
            if sites := notes.get("undefined_stereo_sites"):
                print(
                    f"{series.ids[i]}: undefined stereo at {', '.join(sites)}. "
                    "Check the input before FEP.",
                    file=sys.stderr,
                )
        pocket = read_pocket(pdb, series.mols[series.ref])
        result = plan(series, pocket, cfg)
        export(out, result.series, pocket, cfg, result, receptor=pdb)
    except (ValueError, RuntimeError, OSError, OverflowError, csv.Error) as e:
        print(f"fastmapper: {e}", file=sys.stderr)
        return 2
    print(
        f"{len(result.poses)}/{len(result.series.ids)} poses, {len(result.selected)} pairs, "
        f"{len(result.components)} component(s), {result.times['total']:.2f} s -> {out}"
    )
    if len(result.components) > 1:
        print(
            "Partial network. Check components, isolates and ligand status in report.json.",
            file=sys.stderr,
        )
        return 3
    return 0
