import sys
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem

from fastmapper import gpu


def test_batched_gpu_candidates(monkeypatch):
    mols = [Chem.MolFromSmiles(s) for s in ["C1CCCCCC1", "C1CCCCC1", "N"]]
    pairs = [(1, 0), (0, 1), (0, 2), (2, 2)]
    calls = []

    def result(pair, atoms, bonds, *, canceled=False):
        return SimpleNamespace(
            pair=pair,
            canceled=canceled,
            num_atoms=len(atoms),
            num_bonds=len(bonds),
            atom_mapping=np.array(atoms, dtype=np.int32).reshape(-1, 2),
            bond_mapping=np.array(bonds, dtype=np.int32).reshape(-1, 2),
        )

    def find_mcs(table, **kwargs):
        assert table is mols
        calls.append(kwargs)
        if len(calls) == 1:
            # The smaller ring maps to a path. Its closure bond is absent.
            atoms = [(i, i + 1) for i in range(6)]
            bonds = atoms[:-1]
            return [
                result((1, 0), atoms, bonds),
                result((0, 1), [(1, 0), (2, 1)], [(1, 0)], canceled=True),
            ]
        return [result((0, 2), [], []), result((2, 2), [(0, 0)], [])]

    monkeypatch.setattr(gpu, "_load_backend", lambda: find_mcs)
    monkeypatch.setattr(gpu, "_HOST_BATCH", 2)
    output = gpu.gpu_search(mols, pairs, timeout=3)
    assert [call["pairs"] for call in calls] == [pairs[:2], pairs[2:]]
    for call in calls:
        assert call["mode"] == "pairs" and call["timeout_seconds"] == 3
        assert call["require_gpu"] and call["batch_size"] > 0
        assert call["atom_compare"] == "elements" and call["bond_compare"] == "order_exact"
        assert call["match_formal_charge"] and call["ring_matches_ring_only"]
    assert set(output) == {(1, 0), (2, 2)}
    assert output.timeouts == {(0, 1)}
    query = Chem.MolFromSmarts(output[1, 0])
    assert (query.GetNumAtoms(), query.GetNumBonds()) == (6, 5)
    assert all(mol.HasSubstructMatch(query) for mol in mols[:2])
    assert mols[2].HasSubstructMatch(Chem.MolFromSmarts(output[2, 2]))


def test_gpu_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "nvmolkit.mcs", None)
    assert not gpu.gpu_available()
    with pytest.raises(RuntimeError, match="GPU MCS unavailable"):
        gpu.gpu_search([Chem.MolFromSmiles("C")], [(0, 0)], timeout=1)
    assert gpu.gpu_search([], [], timeout=1) == {}


def test_gpu_failure_is_not_silent(monkeypatch):
    def broken_backend(*args, **kwargs):
        raise ValueError("queue overflow")

    monkeypatch.setattr(gpu, "_load_backend", lambda: broken_backend)
    with pytest.raises(RuntimeError, match="queue overflow"):
        gpu.gpu_search([Chem.MolFromSmiles("CC")], [(0, 0)], timeout=1)


def test_gpu_invalid_rows_do_not_enter_rdkit(monkeypatch):
    mols = [Chem.MolFromSmiles("CCCO") for _ in range(4)]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2)]

    def result(pair, atoms, bonds):
        return SimpleNamespace(
            pair=pair,
            canceled=False,
            num_atoms=3,
            num_bonds=2,
            atom_mapping=np.array(atoms),
            bond_mapping=np.array(bonds),
        )

    def backend(*args, **kwargs):
        atoms = [(0, 0), (1, 1), (2, 2)]
        bonds = [(0, 0), (1, 1)]
        return [
            result((0, 1), [(0, 0), (1, 1), (2, 1)], bonds),
            result((0, 2), [(0, 0), (1, 1), (5, 2)], bonds),
            result((0, 3), atoms, [(0, 1), (1, 0)]),
            result((1, 2), atoms, bonds),
        ]

    monkeypatch.setattr(gpu, "_load_backend", lambda: backend)
    assert set(gpu.gpu_search(mols, pairs, timeout=2)) == {(1, 2)}


def test_gpu_real_device():
    if not gpu.gpu_available():
        pytest.skip("requires nvMolKit and an NVIDIA CUDA GPU")
    mols = [Chem.MolFromSmiles(s) for s in ["Cc1ccccc1", "Oc1ccccc1", "Cc1ccc(F)cc1"]]
    candidates = gpu.gpu_search(mols, [(1, 0), (2, 0)], timeout=5)
    assert set(candidates) == {(1, 0), (2, 0)}
    ring = Chem.MolFromSmarts(candidates[1, 0])
    assert (ring.GetNumAtoms(), ring.GetNumBonds()) == (6, 6)
    assert Chem.MolFromSmarts(candidates[2, 0]).GetNumAtoms() == 7
    for (i, j), smarts in candidates.items():
        query = Chem.MolFromSmarts(smarts)
        assert mols[i].HasSubstructMatch(query)
        assert mols[j].HasSubstructMatch(query)
