"""Sparse candidate searches and a budgeted RBFE transformation network."""

from collections import defaultdict
from collections.abc import Iterable
from heapq import heappush, heapreplace

import networkx as nx
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

Pair = tuple[int, int]


def components(n: int, pairs: Iterable[Pair]) -> list[list[int]]:
    """Connected components in input order, including isolated ligands."""
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(pairs)
    return [sorted(group) for group in nx.connected_components(graph)]


def neighbors(mols: list[Chem.Mol], k: int) -> dict[Pair, float]:
    """Union of each ligand's k nearest same-charge Morgan neighbors."""
    return _best_pairs(mols, list(range(len(mols))), set(), k)


def bridge_candidates(
    mols: list[Chem.Mol], components: list[list[int]], seen: set[Pair], k: int
) -> dict[Pair, float]:
    """Offer up to k more same-charge, untried links per component."""
    labels = [-1] * len(mols)
    for label, group in enumerate(components):
        for i in group:
            if not 0 <= i < len(mols) or labels[i] != -1:
                raise ValueError("Components must partition the ligands")
            labels[i] = label
    if -1 in labels:
        raise ValueError("Components must include every ligand")
    return _best_pairs(mols, labels, seen, k)


def _best_pairs(
    mols: list[Chem.Mol], labels: list[int], seen: set[Pair], k: int
) -> dict[Pair, float]:
    if k < 0:
        raise ValueError("k must be non-negative")
    if not k:
        return {}

    by_charge = defaultdict(list)
    for i, mol in enumerate(mols):
        by_charge[Chem.GetFormalCharge(mol)].append(i)

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    # Stream the upper triangle. Keep only k scores per label, with smaller
    # indices preferred for ties, even when many fingerprints are identical.
    best = defaultdict(list)
    for ids in by_charge.values():
        if len({labels[i] for i in ids}) < 2:
            continue
        fps = generator.GetFingerprints([mols[i] for i in ids])
        for offset, i in enumerate(ids[:-1], 1):
            scores = DataStructs.BulkTanimotoSimilarity(fps[offset - 1], fps[offset:])
            for j, score in zip(ids[offset:], scores):
                if labels[i] == labels[j] or (i, j) in seen:
                    continue
                item = (score, -i, -j)
                for heap in (best[labels[i]], best[labels[j]]):
                    if len(heap) < k:
                        heappush(heap, item)
                    elif heap[0] < item:
                        heapreplace(heap, item)
    pairs = {(-a, -b): score for heap in best.values() for score, a, b in heap}
    return dict(sorted(pairs.items()))


def select_edges(n: int, quality: dict[Pair, float], budget: int) -> list[Pair]:
    """Maximize spanning-forest quality, then spend spare edges on cycles.

    The loop heuristic values long, under-covered paths and high-quality
    transformations. Actual RBFE uncertainty requires simulation data.
    """
    if n < 0:
        raise ValueError("Ligand count must be non-negative")
    forest, chords = [], []
    groups = nx.utils.UnionFind(range(n))
    for i, j in sorted(quality, key=lambda e: (-quality[e], e)):
        if not 0 <= i < j < n or not 0 < quality[i, j] <= 1:
            raise ValueError(f"Invalid pair or quality for {(i, j)}")
        if groups[i] == groups[j]:
            chords.append((i, j))
        else:
            groups.union(i, j)
            forest.append((i, j))
    if budget < len(forest):
        raise ValueError(f"Pair budget {budget} is below the minimum of {len(forest)}")
    if budget >= len(quality):
        return forest + chords
    if budget == len(forest):
        return forest
    return forest + _cycles(n, forest, chords, quality, budget - len(forest))


def _cycles(
    n: int, forest: list[Pair], chords: list[Pair], quality: dict[Pair, float], count: int
) -> list[Pair]:
    # Join the forest to a virtual root n for one tree traversal. Chords are
    # internal to components so their paths never traverse the virtual root.
    tree = nx.Graph()
    tree.add_edges_from(forest)
    tree.add_edges_from((n, group[0]) for group in components(n, forest))
    rooted = nx.dfs_tree(tree, n)
    ancestors = dict(nx.tree_all_pairs_lowest_common_ancestor(rooted, n, chords))
    left, right = np.asarray(chords).T
    lca = np.asarray([ancestors[pair] for pair in chords])
    confidence = np.asarray([quality[pair] ** 2 for pair in chords])

    # Entry and exit times give root-to-node sums via a single prefix scan.
    # This uses O(n + |chords|) space, even for an elongated spanning tree.
    enter = np.empty(n + 1, dtype=int)
    leave = np.empty_like(enter)
    for time, (_, node, event) in enumerate(nx.dfs_labeled_edges(rooted, n)):
        if event == "forward":
            enter[node] = time
        elif event == "reverse":
            leave[node] = time
    weights = np.empty(2 * (n + 1))
    covered = np.zeros(n + 1)
    result = []
    for _ in range(count):
        # Each tree edge contributes the decrease in 1/(1+c) from one more
        # covering cycle. With c=0 it is still a bridge in the chosen graph.
        weights[enter] = 1 / ((1 + covered) * (2 + covered))
        weights[leave] = -weights[enter]
        depth = np.cumsum(weights)[enter]
        gain = depth[left] + depth[right] - 2 * depth[lca]
        choice = int(np.argmax(confidence * gain))
        confidence[choice] = -1
        i, j = chords[choice]
        result.append((i, j))
        # The tree path crosses an edge iff exactly one endpoint is below it.
        below_i = (enter <= enter[i]) & (leave >= enter[i])
        below_j = (enter <= enter[j]) & (leave >= enter[j])
        covered[below_i ^ below_j] += 1
    return result
