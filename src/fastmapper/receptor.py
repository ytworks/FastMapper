"""Read the same first-model PDB records for pose scoring and engine preparation."""

from math import dist, isfinite
from pathlib import Path

WATER = {"HOH", "WAT", "DOD", "H2O", "TIP", "TP3", "SOL", "SPC", "T3P", "T4P", "OPC"}


def pdb_records(path):
    """Yield (line number, segment, type, line, xyz, occupancy) in input order.

    Fixed-width PDB fields are ASCII. Free-text annotations can have another
    encoding. Keep one alternate location per atom, including supplied H and
    atoms modeled at zero occupancy. Only pose scoring skips the latter.
    """
    records = {}
    segment, chain = 0, None
    with Path(path).open(encoding="utf-8-sig", errors="replace") as stream:
        for n, line in enumerate(stream, 1):
            record = line[:6].strip()
            if record in {"ENDMDL", "END"}:
                break
            if record not in {"CRYST1", "SSBOND", "SEQRES", "TER", "ATOM", "HETATM"}:
                continue
            # OpenMM reads SEQRES to the end of the line, including old PDB
            # accession and line-number fields beyond the last residue.
            line = line[:70] if record == "SEQRES" else line[:80]
            if not line.isascii():
                raise ValueError(f"Non-ASCII PDB {record} fields at line {n} of {path}")
            if record == "TER":
                chain = None
            if record not in {"ATOM", "HETATM"}:
                records[n] = ((), (n, segment, record, line))
                continue
            if chain != line[21:22]:
                chain = line[21:22]
                segment += 1
            try:
                occ = float(line[54:60].strip() or "1")
                if len(line.rstrip()) < 54 or not isfinite(occ) or occ < 0:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Invalid PDB atom at line {n} of {path}") from exc
            key = segment, record, line[12:16], line[17:27]
            priority = (occ, line[16] == " ", line[16] == "A")
            if key not in records or priority > records[key][0]:
                line = line[:16] + " " + line[17:]
                records[key] = (priority, (n, segment, record, line))
    for priority, item in records.values():
        n, _, record, line = item
        xyz = None
        if record in {"ATOM", "HETATM"} and line[17:20].strip().upper() not in WATER:
            try:
                xyz = tuple(float(line[i : i + 8]) for i in (30, 38, 46))
                if not all(map(isfinite, xyz)):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Invalid PDB atom at line {n} of {path}") from exc
        yield (*item, xyz, priority[0] if priority else None)


def zero_occupancy_warning(count):
    noun = "atom" if count == 1 else "atoms"
    return (
        f"Retained {count} zero-occupancy receptor {noun} excluded from pose scoring. "
        "Review the coordinates in common/protein.pdb and the list in common/manifest.json "
        "before simulation."
    )


def _check_backbone(chain, positions):
    """OpenMM can bond successive residues even across a missing loop."""
    previous = None
    for residue in chain.residues():
        atoms = {atom.name: atom.index for atom in residue.atoms()}
        if previous is not None:
            left, before = previous
            # Same thresholds as cuFEP before its automatic segment capping.
            if "C" in before and "N" in atoms:
                first, second, limit = "C", "N", 1.6
            else:
                first, second, limit = "CA", "CA", 4.2
            if first in before and second in atoms:
                distance = dist(positions[before[first]], positions[atoms[second]])
                if not isfinite(distance) or distance > limit + 1e-6:
                    raise ValueError(
                        f"Internal receptor chain break in chain {chain.id!r} between "
                        f"{left.name}{left.id}{left.insertionCode.strip()} and "
                        f"{residue.name}{residue.id}{residue.insertionCode.strip()} "
                        f"({first}–{second} {distance:.2f} Å). Supply a completed receptor."
                    )
        previous = residue, atoms


def check_receptor(path: Path) -> dict:
    """Check a portable receptor once, in the selected engine's environment."""
    from openmm import unit
    from pdbfixer import PDBFixer

    with Path(path).open(encoding="utf-8-sig", errors="replace") as stream:
        fixer = PDBFixer(pdbfile=stream)
    fixer.findMissingResidues()
    chains = list(fixer.topology.chains())
    sequences = {(s.chainId, tuple(s.residues)) for s in fixer.sequences}
    terminal = {}
    for (idx, position), missing in fixer.missingResidues.items():
        chain = chains[idx]
        residues = list(chain.residues())
        if 0 < position < len(residues):
            raise ValueError(
                f"Missing internal receptor residues in chain {chain.id!r} after "
                f"{residues[position - 1].id} ({' '.join(missing)}). Supply a completed receptor."
            )
        terminal[idx] = terminal.get(idx, 0) + len(missing)

    positions = fixer.positions.value_in_unit(unit.angstrom)
    warnings = []
    for chain in chains:
        names = tuple(res.name for res in chain.residues())
        if chain.index not in terminal and (chain.id, names) not in sequences:
            warnings.append(
                f"No matching SEQRES for chain {chain.id!r} (segment {chain.index + 1}). "
                "Backbone geometry alone cannot exclude missing residues."
            )
        _check_backbone(chain, positions)
    seqres_checked = len(chains) - len(warnings)
    zero_count = sum(occ == 0 for *_, occ in pdb_records(path))
    if zero_count:
        warnings.append(zero_occupancy_warning(zero_count))
    return {
        "chains": len(chains),
        "seqres_checked": seqres_checked,
        "unmodeled_terminal_residues": sum(terminal.values()),
        "warnings": warnings,
    }
