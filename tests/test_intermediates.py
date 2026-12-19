import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from rdkit import Chem

from fastmapper import intermediates, planner
from fastmapper.atoms import heavy_view
from fastmapper.inputs import Series
from fastmapper.intermediates import choose, suggest
from fastmapper.mcs import Search


def settings(mode="auto", length=2):
    return SimpleNamespace(
        intermediates=mode,
        max_intermediates_per_path=length,
        hard_quality=0.45,
        min_improvement=0.1,
        min_core=5,
    )


def proposals(left, right, core, *, connected=False, mode="auto"):
    mols = [heavy_view(Chem.MolFromSmiles(s)) for s in (left, right)]
    q = Chem.MolFromSmarts(core)
    a, b = [m.GetSubstructMatch(q) for m in mols]
    assert a and b
    row = {"mapping": list(zip(a, b)), "similarity": 0.6}
    if connected:
        row["quality"] = 0.32
    return suggest(
        mols,
        [[0, 1]] if connected else [[0], [1]],
        {(0, 1): row},
        [(0, 1)] if connected else [],
        settings(mode),
        {0, 1},
    )


def canon(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))


def test_recombine_and_cap_exocyclic_groups():
    a, b = "c1(F)ccc(Cl)cc1", "c1(Br)ccc(C)cc1"
    suggestions = proposals(a, b, "c1ccccc1")
    assert canon("c1(F)ccc(C)cc1") in suggestions
    assert canon("c1(Br)ccc(Cl)cc1") in suggestions
    assert canon("c1ccccc1") in suggestions
    assert not {canon(a), canon(b)} & suggestions.keys()
    assert 0 < len(suggestions) <= 16
    assert all(parents == {(0, 1)} for parents in suggestions.values())
    assert not proposals(a, b, "c1ccccc1", mode="off")
    assert not proposals(a, b, "c1ccccc1", mode="bridge", connected=True)
    assert proposals(a, b, "c1ccccc1", connected=True)


def test_no_ring_cuts_charge_changes_or_lost_special_hydrogens():
    assert not proposals("c1ccc2c(c1)CCC2", "c1ccc2c(c1)OCC2", "c1ccccc1")
    assert not proposals("Nc1ccccc1", "[NH3+]c1ccccc1", "c1ccccc1")
    assert not proposals("[2H]Cc1ccccc1", "Clc1ccccc1", "c1ccccc1")
    assert not proposals("[H]/N=C(/C)c1ccccc1", "Clc1ccccc1", "c1ccccc1")


def test_saturated_cap_keeps_distant_stereochemistry():
    suggestions = proposals("F[C@H](Cl)c1ccc(OC)cc1", "F[C@H](Cl)c1ccc(Br)cc1", "FC(Cl)c1ccccc1")
    assert canon("F[C@H](Cl)c1ccccc1") in suggestions
    assert all("@" in key for key in suggestions)


def test_methyl_caps_without_sulfonyl_hydrides():
    options = proposals("CCS(=O)(=O)c1ccccc1", "NS(=O)(=O)c1ccccc1", "S(=O)(=O)c1ccccc1")
    assert canon("CS(=O)(=O)c1ccccc1") in options
    assert all("[SH]" not in key for key in options)


def test_boundary_and_per_pair_caps_and_eligible_filter():
    mols = [Chem.MolFromSmiles("c1ccccc1" + "C" * i) for i in range(1, 12)]
    groups = [[0], list(range(1, 11))]
    rows = {
        (0, i): {"mapping": [(k, k) for k in range(6)], "similarity": 1 / i} for i in range(1, 11)
    }
    result = suggest(mols, groups, rows, [], settings(), set(range(11)) - {1})
    assert result["c1ccccc1"] == {(0, i) for i in range(2, 10)}
    long_tail = proposals("c1ccccc1" + "C" * 21, "c1ccccc1F", "c1ccccc1")
    assert len(long_tail) == 16


def test_bridge_first_and_reuse_one_helper_across_three_groups():
    q = {(0, 1): 0.2, (0, 4): 0.95, (1, 4): 0.95, (0, 5): 0.5, (2, 5): 0.6, (3, 5): 0.8}
    parents = {4: {(0, 1)}, 5: {(0, 2), (2, 3)}}
    picked, decisions = choose(4, q, parents, 4, settings())
    assert set(picked) == {(0, 1), (0, 5), (2, 5), (3, 5)}
    assert [d["kind"] for d in decisions] == ["bridge", "bridge"]
    json.dumps(decisions, allow_nan=False)
    assert choose(4, q, parents, 2, settings("bridge")) == ([(0, 1)], [])
    assert choose(4, q, parents, 4, settings("off")) == ([(0, 1)], [])


def test_unaffordable_third_component_does_not_outweigh_a_better_bridge():
    q = {(0, 3): 0.20, (1, 3): 0.25, (2, 3): 0.05, (0, 4): 0.95, (1, 4): 0.95}
    parents = {3: {(0, 1), (1, 2)}, 4: {(0, 1)}}
    picked, _ = choose(3, q, parents, 2, settings())
    assert set(picked) == {(0, 4), (1, 4)}
    # With room for all three endpoints the shared helper connects everyone.
    assert set(choose(3, q, parents, 3, settings())[0]) == {(0, 3), (1, 3), (2, 3)}


def test_rerank_bridges_after_a_merge():
    q = {
        (0, 4): 0.98,
        (1, 4): 0.98,
        (2, 4): 0.98,
        (0, 5): 0.80,
        (1, 5): 0.80,
        (3, 5): 0.30,
        (0, 6): 0.90,
        (3, 6): 0.90,
    }
    parents = {4: {(0, 1), (1, 2)}, 5: {(0, 1), (1, 3)}, 6: {(0, 3)}}
    picked, _ = choose(4, q, parents, 5, settings())
    assert set(picked) == {(0, 4), (1, 4), (2, 4), (0, 6), (3, 6)}


def test_exact_fraction_passes_both_helper_prefilters(monkeypatch):
    # 14 / 25 == 0.56 but 0.56 * 25 rounds up past 14.
    mols = [Chem.MolFromSmiles("C" * 24 + end) for end in ("C", "F")]
    series = Series(["a", "b"], mols, 0, {}, set())
    metrics = {0: {"eligible": True}, 1: {"eligible": True}}
    cfg = planner.Settings(min_fraction=0.56, intermediates="bridge")
    monkeypatch.setattr(intermediates, "suggest", lambda *args: {"C" * 14: {(0, 1)}})

    def skip_geometry(series, parents, search, poses, metrics, pocket, cfg):
        for i in parents:
            metrics[i] = {"eligible": False, "reason": "pose_failed"}
        return {}

    monkeypatch.setattr(planner, "_helper_poses", skip_geometry)
    with ThreadPoolExecutor(max_workers=1) as pool:
        search = Search(mols, 1, pool)
        *_, audit = planner._augment(series, None, search, cfg, {}, metrics, {}, {}, [], 2)
    assert audit["pose_candidates"] == 1


def test_two_helper_path_requires_full_budget_and_explicit_depth():
    q = {(0, 3): 0.5, (3, 4): 0.6, (1, 4): 0.7}
    parents = {3: {(0, 1)}, 4: {(0, 1)}}
    assert choose(3, q, parents, 2, settings()) == ([], [])
    assert choose(3, q, parents, 3, settings(length=1)) == ([], [])
    picked, decisions = choose(3, q, parents, 3, settings())
    assert set(picked) == set(q)
    assert decisions[0]["path"] == [0, 3, 4, 1]
    assert decisions[0]["bottleneck"] == 0.5
    assert decisions[0]["direct_quality"] is None


@pytest.mark.parametrize("quality,replace", [(0.49, False), (0.50, True)])
def test_require_worst_leg_improvement_per_helper(quality, replace):
    q = {(0, 1): 0.3, (0, 2): 0.6, (2, 3): quality, (1, 3): 0.9}
    parents = {2: {(0, 1)}, 3: {(0, 1)}}
    picked, decisions = choose(2, q, parents, 4, settings())
    assert bool(decisions) == replace
    assert set(picked) == (set(q) - {(0, 1)} if replace else {(0, 1)})
    assert choose(2, q, parents, 2, settings()) == ([(0, 1)], [])
    assert choose(2, q, parents, 3, settings("bridge")) == ([(0, 1)], [])


def test_hard_cycle_replacement_requires_room_for_both_legs():
    q = {(0, 1): 0.8, (1, 2): 0.9, (0, 2): 0.3, (0, 3): 0.7, (2, 3): 0.65}
    parents = {3: {(0, 2)}}
    assert choose(3, q, parents, 3, settings())[1] == []
    picked, decisions = choose(3, q, parents, 4, settings())
    assert set(picked) == set(q) - {(0, 2)}
    assert decisions == [
        {"kind": "replace", "path": [0, 3, 2], "bottleneck": 0.65, "direct_quality": 0.3}
    ]
