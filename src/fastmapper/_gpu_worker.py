"""Subprocess entry point. Only this interpreter loads nvMolKit and CUDA."""

import socket
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from rdkit import Chem

from .gpu import GpuDeviceUnavailable, _receive, _send

_GPU_BATCH = 512


def _fragment(a, b, item):
    """Validate native index arrays before passing them back into RDKit."""
    atoms = np.asarray(item.atom_mapping)
    bonds = np.asarray(item.bond_mapping)
    if (
        item.num_bonds < item.num_atoms - 1
        or atoms.shape != (item.num_atoms, 2)
        or bonds.shape != (item.num_bonds, 2)
    ):
        return None
    columns = []
    for array, n, m in (
        (atoms, a.GetNumAtoms(), b.GetNumAtoms()),
        (bonds, a.GetNumBonds(), b.GetNumBonds()),
    ):
        if array.dtype.kind not in "iu":
            return None
        for indices, limit in zip(array.T.tolist(), (n, m)):
            if len(set(indices)) != len(indices) or any(i < 0 or i >= limit for i in indices):
                return None
            columns.append(indices)
    left, right, edges, other = columns
    correspondence = dict(zip(left, right))
    for i, j in zip(edges, other):
        x, y = a.GetBondWithIdx(i), b.GetBondWithIdx(j)
        endpoints = {correspondence.get(x.GetBeginAtomIdx()), correspondence.get(x.GetEndAtomIdx())}
        if endpoints != {y.GetBeginAtomIdx(), y.GetEndAtomIdx()}:
            return None
    # Explicitly list the mapped bonds, or RDKit could close a partial ring.
    return Chem.MolFragmentToSmarts(a, left, edges, isomericSmarts=False)


def _load_backend():
    # Missing optional packages are expected in CPU environments. Import
    # failures in an installed backend must still fail the device test.
    for name in ("nvmolkit", "torch"):
        if find_spec(name) is None:
            raise GpuDeviceUnavailable(f"{name} is not installed")
    from nvmolkit.mcs import findMCS
    from torch import cuda

    if not cuda.is_available() or cuda.get_device_capability() < (7, 0):
        raise GpuDeviceUnavailable("CUDA device with compute capability >= 7.0 required")
    return findMCS


def _search_chunk(find_mcs, mols, pairs, timeout):
    batch = find_mcs(
        mols,
        mode="pairs",
        pairs=pairs,
        atom_compare="elements",
        bond_compare="order_exact",
        match_formal_charge=True,
        ring_matches_ring_only=True,
        timeout_seconds=timeout,
        require_gpu=True,
        batch_size=_GPU_BATCH,
    )
    # Slots retain request order. Empty results retry on CPU, null indicates
    # a canceled native attempt even if it returned a partial mapping.
    rows = []
    for pair, item in zip(pairs, batch):
        if item.pair != pair:
            rows.append("")
        elif item.canceled:
            rows.append(None)
        elif item.num_atoms:
            rows.append(_fragment(mols[pair[0]], mols[pair[1]], item) or "")
        else:
            rows.append("")
    return rows


def _serve(channel):
    mols = []
    package = str(Path(__file__).resolve().parent)
    try:
        try:
            find_mcs = _load_backend()
        except GpuDeviceUnavailable as exc:
            _send(channel, {"package": package, "unavailable": str(exc)})
            return
        _send(channel, {"package": package, "ready": True})
        while True:
            request = _receive(channel)
            mols.extend(Chem.Mol(bytes.fromhex(blob)) for blob in request["mols"])
            pairs = [tuple(pair) for pair in request["pairs"]]
            rows = _search_chunk(find_mcs, mols, pairs, request["timeout"])
            _send(channel, {"rows": rows})
    except EOFError:
        return
    except Exception as exc:
        _send(channel, {"error": f"{type(exc).__name__}: {str(exc)[:512]}"})
        raise SystemExit(1) from exc


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        # Native compiler helpers must not keep the parent's channel open.
        channel.set_inheritable(False)
        _serve(channel)
