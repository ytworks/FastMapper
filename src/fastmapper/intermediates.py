"""Bounded, same-charge intermediate proposals and whole-path selection."""

from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from itertools import pairwise

import networkx as nx
from rdkit import Chem

from . import network
from .atoms import identity

_BOUNDARY_LIMIT = 8
_PROPOSAL_LIMIT = 16


def _branch(mol, anchor, root):
    """Atoms on the root side of an acyclic single bond."""
    seen = {anchor}
    stack = [root]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack.extend(a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors())
    seen.remove(anchor)
    return seen


def _sites(mol, core):
    """Index off-core branches by their common atom's position in the mapping."""
    sites = {}
    for pos, i in enumerate(core):
        branches = []
        for bond in mol.GetAtomWithIdx(i).GetBonds():
            j = bond.GetOtherAtomIdx(i)
            if j in core:
                continue
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                return None
            branches.append((j, _branch(mol, i, j)))
        if branches:
            sites[pos] = branches
    return sites


def _editable(atom):
    # Adding a neighbor changes RDKit's local neighbor order. Do not attach
    # at a stereocenter or an atom participating in a specified double bond.
    return not atom.GetChiralTag() and not any(b.GetStereo() for b in atom.GetBonds())


def _edit(mol, core, sites, positions, donor=None, grafts=None, *, methyl=False):
    """Replace whole pendant groups with H, methyl or a homologous substituent."""
    n = mol.GetNumAtoms()
    rw = Chem.RWMol(Chem.CombineMols(mol, donor) if donor is not None else mol)
    drop = set(range(n, rw.GetNumAtoms()))
    for pos in positions:
        anchor = core[pos]
        old = sites.get(pos, ())
        new = grafts.get(pos, ()) if grafts else ()
        atom = mol.GetAtomWithIdx(anchor)
        nh = atom.GetTotalNumHs() + len(old) - len(new) - int(methyl)
        if not _editable(atom) or nh < 0:
            return None
        # RDKit can sanitize unlikely caps such as sulfonyl hydrides.
        if methyl or nh > atom.GetTotalNumHs():
            allowed = (6, 7, 8, 16) if methyl and nh == atom.GetTotalNumHs() else (6, 7, 8)
            if atom.GetFormalCharge() or atom.GetAtomicNum() not in allowed:
                return None
        if methyl:
            rw.AddBond(anchor, rw.AddAtom(Chem.Atom(6)), Chem.BondType.SINGLE)
        for _, group in old:
            drop.update(group)
        for root, group in new:
            if not _editable(donor.GetAtomWithIdx(root)):
                return None
            drop.difference_update(n + i for i in group)
            rw.AddBond(anchor, n + root, Chem.BondType.SINGLE)
        center = rw.GetAtomWithIdx(anchor)
        center.SetNoImplicit(True)
        center.SetNumExplicitHs(nh)

    rw.BeginBatchEdit()
    for i in drop:
        rw.RemoveAtom(i)
    rw.CommitBatchEdit()
    rw.RemoveAllConformers()
    if Chem.GetFormalCharge(rw) != Chem.GetFormalCharge(mol):
        return None
    if Chem.SanitizeMol(rw, catchErrors=True) or any(
        a.GetNumRadicalElectrons() for a in rw.GetAtoms()
    ):
        return None
    Chem.AssignStereochemistry(rw, cleanIt=True, force=True)
    if any(s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(rw)):
        return None
    return Chem.MolToSmiles(rw)


def _proposals(a, b, mapping):
    left, right = zip(*mapping)
    sa, sb = _sites(a, left), _sites(b, right)
    if sa is None or sb is None:
        return
    parents = ((a, left, sa, b, sb), (b, right, sb, a, sa))
    sites = sorted(sa.keys() | sb.keys())
    for mol, core, own, _, _ in parents:
        if own:
            yield _edit(mol, core, own, own)
    for pos in sites:
        for mol, core, own, donor, other in parents:
            if len(sites) > 1:
                yield _edit(mol, core, own, [pos], donor, other)
            if pos in own and len(own) > 1:
                yield _edit(mol, core, own, [pos])
    for mol, core, own, _, _ in parents:
        for pos in own:
            yield _edit(mol, core, own, [pos], methyl=True)
    # A smaller cap inside a pendant group can retain the terminal ring and
    # allow two gradual substitutions when removal of the whole group fails.
    for mol, core, _, _, _ in parents:
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (
                i in core
                or j in core
                or bond.IsInRing()
                or bond.GetBondType() != Chem.BondType.SINGLE
            ):
                continue
            group = _branch(mol, i, j)
            if core[0] in group:
                i, j = j, i
                group = _branch(mol, i, j)
            yield _edit(mol, [i], {0: [(j, group)]}, [0])


def suggest(mols, groups, candidates, selected, cfg, eligible):
    """Return canonical SMILES and their original parent pairs, without posing."""
    if cfg.intermediates == "off":
        return {}
    labels = {i: k for k, group in enumerate(groups) for i in group}
    originals = [identity(m) for m in mols]
    # Isotopic or stereo-defining H cannot be reconstructed from the heavy view.
    usable = {i for i in eligible if originals[i] == Chem.MolToSmiles(mols[i])}
    known = set(originals)
    boundary = defaultdict(list)
    hard = []
    selected = set(selected)
    for pair, row in candidates.items():
        i, j = pair
        mapping = row.get("mapping")
        if not mapping or len(mapping) < cfg.min_core or i not in usable or j not in usable:
            continue
        if Chem.GetFormalCharge(mols[i]) != Chem.GetFormalCharge(mols[j]):
            continue
        if labels[i] != labels[j]:
            key = tuple(sorted((labels[i], labels[j])))
            boundary[key].append((-row["similarity"], -len(mapping), pair))
        elif cfg.intermediates == "auto" and pair in selected and row["quality"] < cfg.hard_quality:
            hard.append(pair)
    # Give each component pair a first chance before spending slots on repeats.
    ranked = sorted(
        (rank, entry)
        for rows in boundary.values()
        for rank, entry in enumerate(sorted(rows)[:_BOUNDARY_LIMIT])
    )
    counts = Counter()
    parents = []
    for _, (_, _, pair) in ranked:
        a, b = (labels[i] for i in pair)
        if max(counts[a], counts[b]) < _BOUNDARY_LIMIT:
            counts.update((a, b))
            parents.append(pair)
    result = defaultdict(set)
    for i, j in parents + sorted(hard):
        seen = set()
        for smiles in _proposals(mols[i], mols[j], candidates[i, j]["mapping"]):
            if smiles and smiles not in known and smiles not in seen:
                seen.add(smiles)
                result[smiles].add((i, j))
                if len(seen) == _PROPOSAL_LIMIT:
                    break
    return dict(result)


def _pair(i, j):
    return (i, j) if i < j else (j, i)


def _links(path):
    return {_pair(i, j) for i, j in pairwise(path)}


def choose(n_original, quality, parent_pairs, budget, cfg):
    """Select complete validated routes under the original transformation cap.

    A helper is activated only with its full path. Returned indices are those
    of the unfiltered input table, so the caller can compact once at export.
    """
    direct = {p: q for p, q in quality.items() if p[1] < n_original}
    initial = network.select_edges(n_original, direct, budget)
    if cfg.intermediates == "off" or not parent_pairs:
        return initial, []
    groups = network.components(n_original, direct)
    minimum = n_original - len(groups)
    spare = budget - minimum
    if not spare:
        return initial, []

    uf = nx.utils.UnionFind(range(n_original))
    for group in groups:
        uf.union(*group)
    anchors = defaultdict(list)
    links = []
    for i, j in quality:
        if j not in parent_pairs:
            continue
        if i < n_original:
            anchors[j].append(i)
        elif i in parent_pairs and not parent_pairs[i].isdisjoint(parent_pairs[j]):
            links.append((i, j))
    for h, ends in anchors.items():
        ends.sort(key=lambda i: (-quality[i, h], i))

    decisions, used, required, replaced = [], set(), set(), set()

    def accept(path, replace=False):
        nonlocal spare
        ends = _pair(path[0], path[-1])
        edges = _links(path)
        cost = len(edges - required) - int(replace and ends in forest)
        if cost > spare:
            return False
        spare -= cost
        if replace:
            replaced.add(ends)
        else:
            uf.union(*ends)
        used.update(path[1:-1])
        required.update(edges)
        decisions.append(
            {
                "kind": "replace" if replace else "bridge",
                "path": list(path),
                "bottleneck": min(quality[e] for e in edges),
                "direct_quality": direct.get(ends),
            }
        )
        return True

    def representatives(h):
        # One best original per current group. Recompute after every merge.
        best = {}
        for i in anchors[h]:
            best.setdefault(uf[i], i)
        return list(best.values())

    def priority(h, ends):
        count = min(len(ends), spare)
        return -count, -quality[ends[count - 1], h], h

    forest = set(initial[:minimum])
    queue = [priority(h, representatives(h)) for h in anchors]
    heapify(queue)
    while queue and spare >= 2:
        _, _, h = heappop(queue)
        ends = representatives(h)
        if len(ends) < 2:
            continue
        # Merges and spending can only worsen a queued rank. Refresh the
        # current leader until its affordable links beat all other bounds.
        updated = priority(h, ends)
        if queue and updated > queue[0]:
            heappush(queue, updated)
            continue
        first, *others = ends[:spare]
        for last in others:
            if not accept([first, h, last]):
                break
    if cfg.max_intermediates_per_path == 2 and spare:
        routes = []
        for h, k in links:
            if anchors[h] and anchors[k]:
                path = [anchors[h][0], h, k, anchors[k][0]]
                edges = _links(path)
                routes.append((len(edges - required), -min(quality[e] for e in edges), path))
        for _, _, path in sorted(routes):
            if uf[path[0]] != uf[path[-1]]:
                accept(path)

    if cfg.intermediates == "auto" and spare:
        by_pair = defaultdict(set)
        for h, parents in parent_pairs.items():
            for pair in parents:
                by_pair[pair].add(h)
        # Improve mandatory edges before optional cycle edges. Preserve the
        # latter's redundancy by reserving *both* replacement legs.
        for i, j in sorted(initial, key=lambda p: (p not in forest, direct[p], p)):
            score = direct[i, j]
            if score >= cfg.hard_quality or not spare:
                continue
            pool = sorted(by_pair[i, j] - used)
            routes = []
            for h in pool:
                paths = [(i, h, j)]
                if cfg.max_intermediates_per_path == 2:
                    paths.extend((i, h, k, j) for k in pool if h != k and _pair(h, k) in quality)
                for path in paths:
                    helpers = len(path) - 2
                    worst = min(quality.get(e, 0) for e in _links(path))
                    if worst > score and worst + 1e-12 >= score + cfg.min_improvement * helpers:
                        routes.append((helpers, -worst, path))
            if routes:
                accept(min(routes)[-1], replace=True)

    if not decisions:
        return initial, []
    # Discard uncommitted helper edges. Refill remaining cycles over the active
    # graph while retaining any path legs outside its maximum spanning forest.
    active = {p: quality[p] for p in direct.keys() - replaced | required}
    size = max(used) + 1
    minimum = size - len(network.components(size, active))
    mandatory = required - set(network.select_edges(size, active, minimum))
    free = {p: q for p, q in active.items() if p not in mandatory}
    return network.select_edges(size, free, budget - len(mandatory)) + sorted(mandatory), decisions
