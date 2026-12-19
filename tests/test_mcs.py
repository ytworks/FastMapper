from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from rdkit import Chem

from fastmapper import gpu, mcs


def molecules(*smiles):
    return [Chem.MolFromSmiles(s) for s in smiles]


@pytest.fixture
def executor():
    with ThreadPoolExecutor(max_workers=2) as pool:
        yield pool


def test_chirality_depends_on_mapped_neighbor_order():
    a, same, opposite, unspecified = map(
        mcs.Graph, molecules("C[C@H](N)O", "N[C@@H](C)O", "N[C@H](C)O", "NC(C)O")
    )
    query = "CC(N)O"
    assert mcs.mappings(a, same, query) == (((0, 2), (1, 1), (2, 0), (3, 3)),)
    assert not mcs.mappings(a, opposite, query)
    assert not mcs.mappings(a, unspecified, query)


@pytest.mark.parametrize(
    "first,same,opposite",
    [
        ("F/C=C/Cl", "Cl/C=C/F", r"Cl/C=C\F"),
        # The RDKit stereo anchor Cl is replaced by I, but the common F and Br
        # still determine the geometric relationship of the mapped atoms.
        ("F/C(Cl)=C/Br", "F/C(I)=C/Br", r"F/C(I)=C\Br"),
    ],
)
def test_alkene_search_and_stereo_validation(first, same, opposite):
    a, b, c = map(mcs.Graph, molecules(first, same, opposite))
    result = mcs.fmcs([a.mol, b.mol], 1)
    assert result.numAtoms == 4
    assert mcs.mappings(a, b, result.smartsString)
    assert not mcs.mappings(a, c, result.smartsString)


@pytest.mark.parametrize(
    "first,second,query",
    [
        ("CCC", "CC[13CH3]", "CCC"),
        ("CCN", "CC[NH3+]", "CCN"),
        ("CCC", "C=CC", "C~C~C"),
        ("CCC", "CCC", "CC.C"),
        ("F/C=C/Cl", "FC=CCl", "FC=CCl"),
        ("C1CCCCC1", "C1CCCCCC1", "CCCCCC"),
    ],
)
def test_relaxed_query_cannot_bypass_strict_checks(first, second, query):
    a, b = map(mcs.Graph, molecules(first, second))
    assert not mcs.mappings(a, b, query)
    assert not mcs.mappings(b, a, query)


def test_fused_ring_anchor_is_only_for_placement(executor):
    mols = molecules("c1ccccc1", "c1ccc2ccccc2c1")
    search = mcs.Search(mols, 1, executor)
    search.evaluate([(0, 1)])
    anchors = mcs.placement_options(*search.graphs, 1)
    assert len(anchors[0]) == 6
    assert not search.results[0, 1].options


def test_series_reuse_and_incremental_cache(monkeypatch, executor):
    mols = molecules("Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "[NH3+]c1ccccc1")
    search = mcs.Search(mols, 1, executor)
    assert search.stats["series_seeds"] == 1
    assert not search.groups[3]  # same scaffold, different formal charge
    search.evaluate([(0, 1), (0, 1), (1, 2)])
    assert search.stats["seeded"] == search.stats["unique_pairs"] == 2
    assert search.stats["retried"] == 0
    options = search.results[0, 1].options
    assert len(set(options)) == 12  # benzene rotations and reflections
    assert options[0] == tuple((i, i) for i in range(1, 7))
    monkeypatch.setattr(mcs, "fmcs", lambda *args: pytest.fail("recomputed cached MCS"))
    search.evaluate([(0, 1), (1, 2)])


def test_weak_seed_retried_without_seed(monkeypatch, executor):
    mols = molecules("CCCCCCO", "CCCCCCN", "CCCF")
    search = mcs.Search(mols, 1, executor)
    original = mcs.fmcs
    seeds = []

    def weak_seed(pair, timeout, seed):
        seeds.append(seed)
        if seed:
            return SimpleNamespace(smartsString=seed, canceled=False)
        return original(pair, timeout)

    monkeypatch.setattr(mcs, "fmcs", weak_seed)
    search.evaluate([(0, 1)])
    assert seeds == [search.groups[0][0][1], ""]
    result = search.results[0, 1]
    assert result.retried and not result.timeout
    assert result.method == "retry_unseeded" and result.size == 6


def test_timeout_tries_another_shared_seed(monkeypatch, executor):
    mols = molecules("CCOc1ccccc1", "CCOc1ccccc1C", "CCOc1ccc(Cl)cc1", "CCOC")
    search = mcs.Search(mols, 1, executor)
    assert search.stats["series_seeds"] == 2
    seeds = []

    def timeout_once(pair, timeout, seed):
        seeds.append(Chem.MolFromSmarts(seed).GetNumAtoms())
        if len(seeds) == 1:
            return SimpleNamespace(smartsString="", canceled=True)
        return SimpleNamespace(smartsString="CCOc1ccccc1", canceled=False)

    monkeypatch.setattr(mcs, "fmcs", timeout_once)
    search.evaluate([(0, 1)])
    assert seeds == [9, 3]
    assert search.stats["pairs_with_timeout"] == search.stats["retried"] == 1
    assert search.results[0, 1].method == "retry_seeded"
    assert search.results[0, 1].size == 9


def test_unseeded_timeout_reverses_search_but_preserves_mapping_direction(monkeypatch, executor):
    mols = molecules("NCCO", "OCCCl")
    search = mcs.Search(mols, 1, executor)
    calls = []

    def timeout_once(pair, timeout, seed):
        assert not seed
        calls.append(pair)
        return SimpleNamespace(
            smartsString="" if len(calls) == 1 else "OCC", canceled=len(calls) == 1
        )

    monkeypatch.setattr(mcs, "fmcs", timeout_once)
    search.evaluate([(0, 1)])
    assert calls == [mols, mols[::-1]]
    assert search.results[0, 1].options == (((1, 2), (2, 1), (3, 0)),)


def test_gpu_batch_uses_valid_core_and_falls_back_on_partial_or_missing(monkeypatch, executor):
    mols = molecules("Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1")
    pairs = [(0, 1), (0, 2), (1, 2)]
    calls = []

    def batch(table, requested, *, timeout):
        assert table is mols and timeout == 1
        calls.append(requested)
        return {(0, 1): "c1ccccc1", (0, 2): "[#6]:[#6]:[#6]:[#6]"}

    monkeypatch.setattr(gpu, "gpu_search", batch)
    search = mcs.Search(mols, 1, executor, backend="gpu")
    search.evaluate(reversed(pairs))
    search.evaluate(pairs)
    assert calls == [pairs]
    assert search.stats["gpu_requested"] == 3
    assert search.results[0, 1].method == "gpu_checked"
    assert search.stats["seeded"] == 2
    assert all(result.size == 6 for result in search.results.values())


def test_upper_bound_distinguishes_incompatible_ring_systems():
    first, second = map(mcs.Graph, molecules("c1ccccc1Oc2ccccc2", "c1ccccc1Oc2ccccn2"))
    # Only one phenyl ring and the ether O can survive with intact rings.
    assert sum((first.counts & second.counts).values()) == 7


def test_priority_change_alone_does_not_break_an_alkene():
    a, b = map(mcs.Graph, molecules("F/C(Cl)=C/Br", "F/C=C/Br"))
    r = mcs.fmcs([a.mol, b.mol], 1)
    assert r.numAtoms == 4
    assert mcs.mappings(a, b, r.smartsString)
