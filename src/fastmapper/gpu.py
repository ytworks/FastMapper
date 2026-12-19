"""Optional nvMolKit candidate search. Final RBFE mapping is checked on CPU."""

from rdkit import Chem

# Bound both the host mapping arrays and nvMolKit's per-tier GPU batches.
_HOST_BATCH = 4096
_GPU_BATCH = 512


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
    candidates = {}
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
            for pair, item in zip(chunk, batch, strict=True):
                if item.pair != pair:
                    raise ValueError(f"Expected pair {pair}, received {item.pair}")
                if item.canceled or not item.num_atoms:
                    continue
                # The first column indexes the first molecule even for reversed
                # pairs. Keeping only mapped bonds avoids closing a partial ring.
                candidates[pair] = Chem.MolFragmentToSmarts(
                    mols[pair[0]],
                    item.atom_mapping[:, 0].tolist(),
                    item.bond_mapping[:, 0].tolist(),
                    isomericSmarts=False,
                )
        except Exception as exc:
            raise RuntimeError(
                f"nvMolKit GPU MCS failed in batch starting at pair {start}: {exc}"
            ) from exc
    return candidates
