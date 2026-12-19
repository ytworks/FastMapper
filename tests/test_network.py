import networkx as nx
import pytest
from rdkit import Chem

from fastmapper.network import bridge_candidates, components, neighbors, select_edges


def test_neighbors_are_union_of_chiral_same_charge_top_k():
    mols = [
        Chem.MolFromSmiles(s)
        for s in ("C[C@H](F)O", "C[C@@H](F)O", "C[C@H](F)O", "CC[NH3+]", "C[NH3+]", "[Cl-]")
    ]
    result = neighbors(mols, 1)
    assert result.keys() == {(0, 1), (0, 2), (3, 4)}
    assert result[0, 2] == 1.0 > result[0, 1]
    assert len(neighbors(mols, 100)) == 4
    assert neighbors(mols, 0) == {}


def test_bridge_candidates_exclude_known_and_internal_edges():
    # Equal scores test the input-order tie breaker. One proposal per group.
    mols = [Chem.MolFromSmiles("CCC")] * 6 + [Chem.MolFromSmiles("[Na+]")]
    groups = [[0, 1], [2, 3], [4, 5], [6]]
    seen = {(0, 2), (0, 3)}
    result = bridge_candidates(mols, groups, seen, k=1)
    assert result == {(0, 4): 1.0, (1, 2): 1.0}
    assert bridge_candidates(mols, [list(range(6)), [6]], set(), k=8) == {}


def test_maximum_quality_forest_keeps_isolates_and_respects_budget():
    quality = {(0, 1): 0.8, (0, 2): 0.9, (1, 2): 0.9, (3, 5): 0.3}
    selected = select_edges(6, quality, 3)
    assert selected == [(0, 2), (1, 2), (3, 5)]
    assert components(6, selected) == [[0, 1, 2], [3, 5], [4]]
    assert set(select_edges(6, quality, 100)) == set(quality)
    with pytest.raises(ValueError, match="minimum of 3"):
        select_edges(6, quality, 2)
    assert select_edges(3, {}, 1) == []


def test_spare_budget_prefers_newly_covered_bridges_and_high_quality():
    chain = {(i, i + 1): 1.0 for i in range(6)}
    quality = chain | {(0, 3): 0.9, (1, 3): 0.89, (3, 6): 0.8, (0, 6): 0.1}
    selected = select_edges(7, quality, 8)
    assert selected[6:] == [(0, 3), (3, 6)]
    assert not list(nx.bridges(nx.Graph(selected)))
    assert select_edges(7, dict(reversed(quality.items())), 8) == selected


def test_cycle_allocation_across_multiple_components_with_branches():
    tree = {(0, 1): 1, (1, 2): 1, (1, 3): 1, (4, 5): 1, (5, 6): 1}
    quality = tree | {(0, 2): 0.9, (2, 3): 0.87, (4, 6): 0.85}
    selected = select_edges(8, quality, 7)
    assert selected[5:] == [(0, 2), (4, 6)]
    assert components(8, selected) == [[0, 1, 2, 3], [4, 5, 6], [7]]
