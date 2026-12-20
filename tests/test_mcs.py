from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper import gpu, mcs
from fastmapper.atoms import heavy_view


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


def test_native_search_owns_each_input_across_overlapping_groups_pairs_and_anchors(
    monkeypatch, executor
):
    mols = molecules("Cc1nc2ccccc2[nH]1", "Oc1nc2ccccc2[nH]1", "Nc1nc2ccccc2[nH]1", "CCO")
    native = mcs.rdFMCS.FindMCS
    inputs = []

    def observe(table, params):
        # Keep the objects alive so repeated allocations cannot reuse their ids.
        inputs.extend(table)
        return native(table, params)

    monkeypatch.setattr(mcs.rdFMCS, "FindMCS", observe)
    search = mcs.Search(mols, 1, executor)
    assert len(inputs) == 4 + 3  # charge class and its fused-ring scaffold subset
    search.evaluate([(0, 1), (0, 2)])
    assert len(inputs) >= 7 + 4
    n = len(inputs)
    assert mcs.placement_options(search.graphs[0], search.graphs[1], 1)
    assert len(inputs) == n + 2
    assert len(set(map(id, mols + inputs))) == len(mols) + len(inputs)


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
    assert not search.results[0, 1].timeout
    assert search.results[0, 1].any_timeout
    assert search.stats["adopted_timeouts"] == 0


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

    def batch(self, table, requested, *, timeout):
        assert table is mols and timeout == 1
        calls.append(requested)
        return {(0, 1): "c1ccccc1", (0, 2): "[#6]:[#6]:[#6]:[#6]"}

    monkeypatch.setattr(gpu.GpuSession, "search", batch)
    search = mcs.Search(mols, 1, executor, backend="gpu")
    search.evaluate(reversed(pairs))
    search.evaluate(pairs)
    assert calls == [pairs]
    assert search.stats["gpu_requested"] == 3
    assert search.stats["gpu_fallback_pairs"] == 2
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


@pytest.mark.parametrize("legacy", [True, False])
def test_stereo_perception_modes_mapping_and_3d(legacy):
    old = Chem.GetUseLegacyStereoPerception()
    try:
        Chem.SetUseLegacyStereoPerception(legacy)
        a, same, opposite = map(mcs.Graph, molecules("F/C=C/Cl", "Cl/C=C/F", r"Cl/C=C\F"))
        assert mcs.mappings(a, same, "FC=CCl")
        assert not mcs.mappings(a, opposite, "FC=CCl")
        for smiles in ["F/C=C/Cl", "[H]/N=C(/C)c1ccccc1"]:
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            for reverse in [False, True]:
                other = smiles.replace("/", "\\", 1) if reverse else smiles
                pose = Chem.AddHs(Chem.MolFromSmiles(other))
                assert AllChem.EmbedMolecule(pose, randomSeed=42) == 0
                Chem.AssignStereochemistryFrom3D(pose, replaceExistingTags=True)
                assert mcs.same_stereo(mol, pose) is not reverse
    finally:
        Chem.SetUseLegacyStereoPerception(old)


@pytest.mark.parametrize(
    "first,second,size",
    [
        ("O=C(NCc1ccccc1)c1ccccc1", "O=C(N[C@@H](C)c1ccccc1)c1ccccc1", 16),
        ("C/C=C/c1ccc(C(N)=O)cc1", "C=Cc1ccc(C(N)=O)cc1", 11),
        ("F[C@H](Cl)Br", "F[C@](Cl)(Br)C", 4),
    ],
)
def test_creation_of_stereocenter_or_stereobond(executor, first, second, size):
    search = mcs.Search(molecules(first, second), 1, executor)
    search.evaluate([(0, 1), (1, 0)])
    assert search.results[0, 1].size == search.results[1, 0].size == size


@pytest.mark.parametrize(
    "first,second,size",
    [
        ("C[C@H](O)CCc1ccc(C(N)=O)cc1", "C[C@@H](O)CCc1ccc(C(N)=O)cc1", 11),
        ("C/C=C/c1ccc(C(N)=O)cc1", r"C/C=C\c1ccc(C(N)=O)cc1", 10),
        ("O=C(NCc1ccccc1)c1ccccc1OC", "O=C(NCc1ccccc1)c1ccccc1O[13CH3]", 17),
        ("O=C(NCc1ccccc1)c1ccccc1", "O=C(NCc1ccccc1)c1ccc2ccccc2c1", 10),
    ],
)
def test_recover_strict_component_after_rejected_raw_match(executor, first, second, size):
    search = mcs.Search(molecules(first, second), 1, executor)
    search.evaluate([(0, 1), (1, 0)])
    for result in search.results.values():
        assert result.retried
        assert result.size == size
        assert all(len(option) == size for option in result.options)


def test_alkene_recovery_never_retains_both_conflicting_endpoints(executor):
    search = mcs.Search(molecules("CCC/C=C/CCC", r"CCC/C=C\CCC"), 1, executor)
    search.evaluate([(0, 1), (1, 0)])
    for result in search.results.values():
        assert result.size == 4
        assert {frozenset(dict(m)) for m in result.options} == {
            frozenset(range(4)),
            frozenset(range(4, 8)),
        }
        for mapping in result.options:
            assert not mcs._stereo_conflicts(*search.graphs, dict(mapping))


def test_equivalent_terminal_permutations_do_not_hide_ring_flip():
    first, second = molecules(
        "NC(=O)c1cc(C(F)(F)F)cc(C(F)(F)F)c1",
        "NC(=O)c1c(Cl)c(C(F)(F)F)cc(C(F)(F)F)c1",
    )
    a, b = mcs.Graph(first), mcs.Graph(second)
    query = mcs.fmcs([first, second], 1)
    for options in (mcs.mappings(a, b, query.smartsString), mcs.placement_options(a, b, 1)):
        assert len(options) == 2
        assert len({dict(option)[4] for option in options}) == 2


def test_terminal_assignment_in_fixed_frame_preserves_isotopes():
    a, b = map(mcs.Graph, molecules("CC(F)(F)[18F]", "CC(F)(F)[18F]"))
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0], [1, 1.1, 0]])
    options = (tuple((i, i) for i in range(5)),)
    best = mcs.optimize_terminals(a, b, options, xyz, xyz[[0, 1, 3, 2, 4]], 0.5)
    assert best == (((0, 0), (1, 1), (2, 3), (3, 2), (4, 4)),)


def test_partial_terminal_groups_can_both_change_the_chosen_leaf():
    g = mcs.Graph(Chem.MolFromSmiles("CC(F)(F)F"))
    xyz = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    other = np.array([[0, 0, 0], [0, 0, 0], [1.4, 0, 0], [2.2, 0, 0], [3.1, 0, 0]])
    partial = (((0, 0), (1, 1), (2, 2)),)
    assert mcs.optimize_terminals(g, g, partial, xyz, other, 0.15) == (((0, 0), (1, 1), (4, 4)),)


def test_extend_preserves_cached_results(executor):
    search = mcs.Search(molecules("Cc1ccccc1", "Oc1ccccc1"), 1, executor)
    search.evaluate([(0, 1)])
    old = search.results[0, 1]
    assert list(search.extend(molecules("Fc1ccccc1"))) == [2]
    search.evaluate([(0, 1), (1, 2)])
    assert search.results[0, 1] is old
    assert search.results[1, 2].size == 6
    assert search.stats["unique_pairs"] == 2


@pytest.mark.parametrize(
    "first,opposite",
    [
        ("[H]/N=C(/C)c1ccccc1", r"[H]/N=C(\C)c1ccccc1"),
        ("[2H][C@H](Cl)F", "[2H][C@@H](Cl)F"),
    ],
)
def test_preserved_explicit_hydrogen_defines_heavy_mapping_stereo(first, opposite):
    a, b = [mcs.Graph(heavy_view(m)) for m in molecules(first, opposite)]
    query = Chem.MolToSmarts(a.mol)
    assert mcs.mappings(a, a, query)
    assert not mcs.mappings(a, b, query)


def test_reject_cut_ring_even_when_both_fused_systems_match():
    a = mcs.Graph(Chem.MolFromSmiles("c1ccc2ccccc2c1"))
    assert not mcs.mappings(a, a, "c1ccccc1")


def test_canceled_gpu_attempt_does_not_penalize_completed_fallback(monkeypatch, executor):
    rows = gpu.Candidates()
    rows.timeouts.add((0, 1))
    monkeypatch.setattr(gpu.GpuSession, "search", lambda *args, **kwargs: rows)
    search = mcs.Search(molecules("CCCC", "CCCO"), 1, executor, backend="gpu")
    search.evaluate([(0, 1)])
    result = search.results[0, 1]
    assert result.size == 3 and result.any_timeout and not result.timeout
    assert search.stats["pairs_with_timeout"] == 1 and search.stats["adopted_timeouts"] == 0
