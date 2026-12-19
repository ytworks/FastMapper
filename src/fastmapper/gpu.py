"""Optional nvMolKit candidate search. Final RBFE mapping is checked on CPU."""

import numpy as np
from rdkit import Chem

# Bound both the host mapping arrays and nvMolKit's per-tier GPU batches.
_HOST_BATCH = 4096
_GPU_BATCH = 512


class Candidates(dict):
    """SMARTS by requested pair, keeping timeout diagnostics across CPU retries."""

    def __init__(self):
        super().__init__()
        self.timeouts = set()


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
    # Keep CUDA and PyTorch entirely optional for CPU runs.
    try:
        from nvmolkit.mcs import findMCS
        from torch import cuda

        if not cuda.is_available() or cuda.get_device_capability() < (7, 0):
            raise RuntimeError("CUDA device with compute capability >= 7.0 required")
    except Exception as exc:
        raise RuntimeError(
            f"GPU MCS unavailable. Check nvMolKit, RDKit and CUDA (docs/gpu.md): {exc}"
        ) from exc
    return findMCS


def gpu_available() -> bool:
    """Check library loading and device availability without running an MCS."""
    try:
        _load_backend()
    except RuntimeError:
        return False
    return True


def gpu_search(
    mols: list[Chem.Mol], pairs: list[tuple[int, int]], *, timeout: int
) -> dict[tuple[int, int], str]:
    """Return completed, nonempty candidate SMARTS in the supplied pair orientation.

    GPU MCS lacks complete-ring and stereochemistry constraints. Never treat a
    fragment here as a validated RBFE atom mapping. Timeout is per pair in seconds.
    """
    if not pairs:
        return {}
    find_mcs = _load_backend()
    candidates = Candidates()
    for start in range(0, len(pairs), _HOST_BATCH):
        chunk = pairs[start : start + _HOST_BATCH]
        try:
            batch = find_mcs(
                mols,
                mode="pairs",
                pairs=chunk,
                atom_compare="elements",
                bond_compare="order_exact",
                match_formal_charge=True,
                ring_matches_ring_only=True,
                timeout_seconds=timeout,
                require_gpu=True,
                batch_size=_GPU_BATCH,
            )
            for pair, item in zip(chunk, batch):
                if item.pair != pair:
                    continue
                if item.canceled:
                    candidates.timeouts.add(pair)
                    continue
                if not item.num_atoms:
                    continue
                fragment = _fragment(mols[pair[0]], mols[pair[1]], item)
                if fragment:
                    candidates[pair] = fragment
        except Exception as exc:
            raise RuntimeError(
                f"nvMolKit GPU MCS failed in batch starting at pair {start}: {exc}"
            ) from exc
    return candidates
