"""Series seeding, batched MCS and chemically checked symmetry alternatives."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from scipy.optimize import linear_sum_assignment

from .atoms import full_molecule

Pair = tuple[int, int]
Mapping = tuple[Pair, ...]
_TETRA = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
_CIS = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
_GEOMETRIC = (*_CIS, Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)


def same_stereo(mol: Chem.Mol, observed: Chem.Mol) -> bool:
    """Compare specified stereochemistry before and after 3D assignment on a copy.

    The two explicit-H graphs have identical atom and bond order. RDKit can
    choose different stereo anchors under the two perception algorithms.
    """
    if mol.GetNumAtoms() != observed.GetNumAtoms() or mol.GetNumBonds() != observed.GetNumBonds():
        return False
    for first, second in zip(mol.GetAtoms(), observed.GetAtoms()):
        if first.GetChiralTag() in _TETRA and first.GetChiralTag() != second.GetChiralTag():
            return False
    for first, second in zip(mol.GetBonds(), observed.GetBonds()):
        if first.GetStereo() not in _GEOMETRIC:
            continue
        if second.GetStereo() not in _GEOMETRIC:
            return False
        refs, others = first.GetStereoAtoms(), second.GetStereoAtoms()
        if len(refs) != 2 or len(others) != 2:
            return False
        flipped = (refs[0] != others[0]) ^ (refs[1] != others[1])
        if (first.GetStereo() in _CIS) ^ (second.GetStereo() in _CIS) ^ flipped:
            return False
    return True


def _terminal_classes(mol, full):
    """Only collapse heavy leaves interchangeable around the *same* atom."""
    ranks = Chem.CanonicalRankAtoms(full, breakTies=False)
    groups = defaultdict(list)
    for atom in mol.GetAtoms():
        if atom.GetDegree() == 1 and atom.GetAtomicNum() > 1:
            i = atom.GetIdx()
            groups[atom.GetNeighbors()[0].GetIdx(), ranks[i]].append(i)
    return tuple(tuple(group) for group in groups.values() if len(group) > 1)


def symmetry_matches(mol: Chem.Mol, query: Chem.Mol, terminals=None):
    """Cap distinct orientations after collapsing equivalent terminal permutations."""
    if terminals is None:
        terminals = _terminal_classes(mol, full_molecule(mol))
    params = Chem.SubstructMatchParameters()
    params.uniquify = False
    params.maxMatches = 24
    if terminals:
        representative = list(range(mol.GetNumAtoms()))
        order = {}
        for group in terminals:
            for rank, i in enumerate(group):
                representative[i] = group[0]
                order[i] = rank
        seen = set()

        def distinct(_, hit):
            key = tuple(representative[i] for i in hit)
            if key in seen:
                return False
            seen.add(key)
            return True

        params.setExtraFinalCheck(distinct)
        if hasattr(params, "setExtraAtomCheckFunc"):
            # Break factorial branches early when this RDKit supports it.
            # A query's first leaf can always take the first interchangeable
            # atom on that parent, its second need use at most two, etc.
            prior = Counter()
            limit = {}
            for atom in query.GetAtoms():
                if atom.GetDegree() == 1:
                    parent = atom.GetNeighbors()[0].GetIdx()
                    limit[atom.GetIdx()] = prior[parent]
                    prior[parent] += 1
            params.setExtraAtomCheckFunc(
                lambda q, t: order.get(t.GetIdx(), 0) <= limit.get(q.GetIdx(), 0)
            )
    return mol.GetSubstructMatches(query, params)


def optimize_terminals(a: Graph, b: Graph, options, xyz_a, xyz_b, max_distance):
    """Resolve local equivalent leaves using actual receptor-frame coordinates.

    A row in each assignment is an already mapped partner. A column is any
    chemically equivalent leaf, including unused ones in a partial group.
    Prefer assignments that satisfy the distance cutoff, then minimize RMSD.
    """
    if not a.terminals and not b.terminals:
        return tuple(options)

    def assign(mapping, groups, other_groups, source, target):
        updated = dict(mapping)
        for group in groups:
            partners = [updated.pop(i) for i in group if i in updated]
            if not partners:
                continue
            count = len(partners)
            # A partial MCS may leave equivalent leaves unused on *both*
            # sides. Solve the joint k-pair assignment, allowing a switch on
            # each side simultaneously. Never steal a leaf from another group.
            if count < len(group):
                for other in other_groups:
                    if set(partners) < set(other) and set(other).isdisjoint(updated.values()):
                        partners = list(other)
                        break
            d2 = np.square(source[list(group), None] - target[partners]).sum(axis=2)
            cost = d2 + (d2 > max_distance**2) * (len(group) * d2.max() + 1)
            if count < len(partners):
                p, q = d2.shape
                cost = np.pad(cost, ((0, q - count), (0, p - count)))
                cost[p:, q:] = np.inf
            rows, cols = linear_sum_assignment(cost)
            updated.update(
                (group[i], partners[j])
                for i, j in zip(rows, cols)
                if i < len(group) and j < len(partners)
            )
        return {j: i for i, j in updated.items()}

    best = []
    for opt in options:
        swapped = assign(opt, a.terminals, b.terminals, xyz_a, xyz_b)
        result = assign(swapped, b.terminals, a.terminals, xyz_b, xyz_a)
        best.append(tuple(sorted(result.items())))
    return tuple(best)


def _find_mcs(mols, params):
    # FindMCS releases the GIL and lazily initializes fused-ring data in each
    # input. Overlapping series, pairs and pose anchors can share a molecule.
    # Give each native call its own graph while preserving the atom indices.
    return rdFMCS.FindMCS([Chem.Mol(mol) for mol in mols], params)


def fmcs(mols: list[Chem.Mol], timeout: int, seed: str = ""):
    params = rdFMCS.MCSParameters()
    params.Timeout = timeout
    params.InitialSeed = seed
    params.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    atoms = params.AtomCompareParameters
    atoms.MatchFormalCharge = True
    # The FMCS chiral flag can truncate identical fused rings. Check stereo
    # against matched neighbors in _stereo_conflicts, including E/Z priority changes.
    atoms.RingMatchesRingOnly = atoms.CompleteRingsOnly = True
    bonds = params.BondCompareParameters
    bonds.RingMatchesRingOnly = bonds.CompleteRingsOnly = True
    bonds.MatchFusedRings = bonds.MatchFusedRingsStrict = True
    return _find_mcs(mols, params)


class Graph:
    """Index atom labels, local stereochemistry and bonds once per input."""

    def __init__(self, mol: Chem.Mol):
        self.mol = mol
        self.labels = []
        self.neighbors = []
        self.stereo = {}
        self.bonds = {}
        self.double = {}
        self.potential_atoms = set()
        self.potential_bonds = set()
        full = full_molecule(mol)
        self.terminals = _terminal_classes(mol, full)
        # Negative tokens represent specific types of H on an individual
        # neighbor list. This preserves N-H imine and isotope-defined stereo.
        tokens = [
            -1 - a.GetIsotope() if a.GetAtomicNum() == 1 else a.GetIdx() for a in full.GetAtoms()
        ]
        self.all_neighbors = []
        for info in Chem.FindPotentialStereo(full):
            if info.type == Chem.StereoType.Atom_Tetrahedral:
                self.potential_atoms.add(info.centeredOn)
            elif info.type == Chem.StereoType.Bond_Double:
                bond = full.GetBondWithIdx(info.centeredOn)
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                self.potential_bonds.update(((i, j), (j, i)))
        rings = mol.GetRingInfo()
        for atom in mol.GetAtoms():
            i = atom.GetIdx()
            self.labels.append(
                (
                    atom.GetAtomicNum(),
                    atom.GetFormalCharge(),
                    atom.GetIsAromatic(),
                    rings.NumAtomRings(i),
                    atom.GetIsotope(),
                )
            )
            self.neighbors.append(tuple(a.GetIdx() for a in atom.GetNeighbors()))
            original = full.GetAtomWithIdx(i)
            self.all_neighbors.append(tuple(tokens[a.GetIdx()] for a in original.GetNeighbors()))
            tag = original.GetChiralTag()
            if tag in _TETRA:
                self.stereo[i] = tag
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            self.bonds[i, j] = self.bonds[j, i] = (
                bond.GetBondType(),
                rings.NumBondRings(bond.GetIdx()),
            )
        for bond in full.GetBonds():
            if bond.GetStereo() in _GEOMETRIC:
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                a, b = (tokens[k] for k in bond.GetStereoAtoms())
                z = bond.GetStereo() in _CIS
                self.double[i, j] = (a, b, z)
                self.double[j, i] = (b, a, z)
        self.ring_systems = {}
        self.counts = self._intact_counts()

    def _intact_counts(self):
        """Upper bound ingredients for mappings that keep ring systems intact.

        A ring system can only be mapped to one with the same atom-label
        multiset. Counting isolated carbon atoms instead can trigger costly
        retries for e.g. replacement of a phenyl group by a pyridyl group.
        """
        counts = Counter()
        visited = set()
        for i, label in enumerate(self.labels):
            if not label[3]:
                counts[label, ()] += 1
            elif i not in visited:
                system = {i}
                stack = [i]
                while stack:
                    x = stack.pop()
                    for y in self.neighbors[x]:
                        if y not in system and self.bonds[x, y][1]:
                            stack.append(y)
                            system.add(y)
                visited.update(system)
                for x in system:
                    self.ring_systems[x] = system
                signature = tuple(sorted(self.labels[x] for x in system))
                for atom_label in signature:
                    counts[atom_label, signature] += 1
        return counts


def _odd_permutation(order: list[int]) -> bool:
    return sum(a > b for i, a in enumerate(order) for b in order[i + 1 :]) % 2 == 1


def _stereo_conflicts(a: Graph, b: Graph, match: dict[int, int]) -> set[int]:
    """Conflicting sites in A. Non-stereogenic and unspecified are distinct."""
    bad = set()
    if not (a.stereo or b.stereo or a.double or b.double):
        return bad
    for i, j in match.items():
        if (i in a.stereo) != (j in b.stereo):
            if (i not in a.stereo and i in a.potential_atoms) or (
                j not in b.stereo and j in b.potential_atoms
            ):
                bad.add(i)
            continue
        if i in a.stereo:
            src = a.all_neighbors[i]
            dst = b.all_neighbors[j]
            if len(src) != len(dst):
                bad.add(i)
                continue
            mapped = [n if n < 0 else match.get(n) for n in src]
            order = [dst.index(n) if n in dst else -1 for n in mapped]
            if order.count(-1) > 1:
                bad.add(i)
                continue
            if -1 in order:
                order[order.index(-1)] = next(x for x in range(len(dst)) if x not in order)
            if (a.stereo[i] != b.stereo[j]) != _odd_permutation(order):
                bad.add(i)
    if not (a.double or b.double):
        return bad

    # A descriptor may change solely because a priority changed. Compare an
    # actual pair of corresponding substituents on each side of the double bond.
    def flipped(i, j, ref, ref1):
        for n in a.all_neighbors[i]:
            if n != j and n in match:
                return (n != ref) ^ (match[n] != ref1)
        # Imine N-H, or the only retained neighbor is an isotope-matched H.
        for n in a.all_neighbors[i]:
            if n < 0 and n in b.all_neighbors[match[i]]:
                return (n != ref) ^ (n != ref1)
        return None

    for (i, j), (left, right, z) in a.double.items():
        if i >= j or i not in match or j not in match:
            continue
        other = b.double.get((match[i], match[j]))
        if not other:
            if (match[i], match[j]) in b.potential_bonds:
                bad.update((i, j))
            continue
        a1, b1, z1 = other
        x, y = flipped(i, j, left, a1), flipped(j, i, right, b1)
        if x is None or y is None or z ^ z1 ^ x ^ y:
            bad.update((i, j))
    inv = {j: i for i, j in match.items()}
    for i, j in b.double:
        if i < j and i in inv and j in inv:
            pair = inv[i], inv[j]
            if pair not in a.double and pair in a.potential_bonds:
                bad.update(pair)
    return bad


def _embeddings(graph: Graph, query: Chem.Mol, ring_atoms, edges):
    # Build an induced subgraph signature. Reject broken rings even when
    # the candidate came from a relaxed GPU search or an imperfect seed.
    hits = symmetry_matches(graph.mol, query, graph.terminals)
    for hit in hits:
        if any(bool(graph.labels[i][3]) != ring for i, ring in zip(hit, ring_atoms)):
            continue
        subset = set(hit)
        if any(not system <= subset for i, system in graph.ring_systems.items() if i in subset):
            continue
        if sum(n in subset for i in hit for n in graph.neighbors[i]) != 2 * len(edges):
            continue
        bonds = [graph.bonds[hit[i], hit[j]] for i, j, _ in edges]
        if any(bool(bond[1]) != edge[2] for bond, edge in zip(bonds, edges)):
            continue
        yield (tuple(graph.labels[i] for i in hit), tuple(bonds)), hit


def mappings(a: Graph, b: Graph, smarts: str) -> tuple[Mapping, ...]:
    if not smarts:
        return ()
    q = Chem.MolFromSmarts(smarts)
    if q is None or q.GetNumAtoms() < 3 or len(Chem.GetMolFrags(q)) != 1:
        return ()
    Chem.GetSymmSSSR(q)
    ring_atoms = [atom.IsInRing() for atom in q.GetAtoms()]
    edges = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.IsInRing()) for bond in q.GetBonds()
    ]
    variants = {}
    for (label1, left), (label2, right) in product(
        _embeddings(a, q, ring_atoms, edges), _embeddings(b, q, ring_atoms, edges)
    ):
        if label1 != label2:
            continue
        mapping = tuple(sorted(zip(left, right)))
        if mapping in variants or _stereo_conflicts(a, b, dict(mapping)):
            continue
        # Prefer similar substitution patterns for the first embedding.
        variants[mapping] = sum(abs(len(a.neighbors[i]) - len(b.neighbors[j])) for i, j in mapping)
    return tuple(sorted(variants, key=lambda m: (variants[m], m)))


def _strict_components(
    a: Graph, b: Graph, match: dict[int, int], *, check_stereo=True, split_double=True
):
    """Remove conflicts and any ring systems they open until the map is stable.

    This only shrinks an FMCS hit. It is a bounded recovery heuristic, not a
    guarantee of globally maximal size. Both graphs must induce the same bonds.
    """
    while len(match) >= 3:
        inv = {j: i for i, j in match.items()}
        bad = {i for i, j in match.items() if a.labels[i] != b.labels[j]}
        for i, j in match.items():
            if i in a.ring_systems and not a.ring_systems[i].issubset(match):
                bad.add(i)
            if j in b.ring_systems and not b.ring_systems[j].issubset(inv):
                bad.add(i)
            for n in a.neighbors[i]:
                if n in match and a.bonds[i, n] != b.bonds.get((j, match[n])):
                    bad.update((i, n))
            for n in b.neighbors[j]:
                if n in inv and (i, inv[n]) not in a.bonds:
                    bad.update((i, inv[n]))
        if not bad and check_stereo:
            bad = _stereo_conflicts(a, b, match)
            # One conflicting E/Z bond can be cut from either end. Recheck
            # both smaller maps, branching at most once per raw embedding.
            if split_double and len(bad) == 2:
                i, j = sorted(bad)
                if (i, j) in a.double and (match[i], match[j]) in b.double:
                    for drop in (i, j):
                        trimmed = match.copy()
                        del trimmed[drop]
                        yield from _strict_components(a, b, trimmed, split_double=False)
                    return
        if not bad:
            break
        for i in bad:
            del match[i]

    unseen = set(match)
    while len(unseen) >= 3:
        stack = [unseen.pop()]
        component = []
        while stack:
            i = stack.pop()
            component.append((i, match[i]))
            for n in a.neighbors[i]:
                if n in unseen:
                    unseen.remove(n)
                    stack.append(n)
        if len(component) >= 3:
            yield tuple(sorted(component))


def _recover(a: Graph, b: Graph, smarts: str):
    query = Chem.MolFromSmarts(smarts)
    if query is None or query.GetNumAtoms() < 3:
        return ()
    best = {}
    size = 3
    for left, right in product(*(symmetry_matches(g.mol, query, g.terminals) for g in (a, b))):
        for opt in _strict_components(a, b, dict(zip(left, right))):
            if len(opt) < size:
                continue
            if len(opt) > size:
                size = len(opt)
                best.clear()
            best[opt] = sum(abs(len(a.neighbors[i]) - len(b.neighbors[j])) for i, j in opt)
    return tuple(sorted(best, key=lambda m: (best[m], m)))


@dataclass(frozen=True)
class Result:
    options: tuple[Mapping, ...]
    method: str
    retried: bool = False
    timeout: bool = False
    any_timeout: bool = False

    @property
    def size(self):
        return len(self.options[0]) if self.options else 0


class Search:
    """Cache topological results separately from frame-dependent map ranking."""

    def __init__(
        self,
        mols: list[Chem.Mol],
        timeout: int,
        executor: Executor,
        *,
        backend: str = "cpu",
        mode: str = "adaptive",
        gpu_batch_timeout: float = 60,
    ):
        self.mols = mols
        self.graphs = [Graph(m) for m in mols]
        self.timeout = timeout
        self.executor = executor
        self.backend = backend
        self.mode = mode
        self.results: dict[Pair, Result] = {}
        self.stats = Counter()
        self.gpu = None
        if backend == "gpu":
            from .gpu import GpuSession

            self.gpu = GpuSession(gpu_batch_timeout)
            self.stats.update(
                gpu_requested=0,
                gpu_checked=0,
                gpu_fallback_pairs=0,
                gpu_batch_timeouts=0,
                gpu_worker_exits=0,
                gpu_backend_errors=0,
            )
        self.groups = [[] for _ in mols]
        self._seeds = defaultdict(dict)
        if mode != "unseeded":
            self._series()

    def close(self):
        if self.gpu is not None:
            self.gpu.close()

    def extend(self, mols: list[Chem.Mol]) -> range:
        """Append candidate ligands without invalidating earlier pair results."""
        start = len(self.graphs)
        self.mols = self.mols[:start] + list(mols)
        for mol in mols:
            self.graphs.append(Graph(mol))
            seeds = self._seeds[Chem.GetFormalCharge(mol)]
            self.groups.append([s for s, q in seeds.items() if mol.HasSubstructMatch(q)])
        return range(start, len(self.graphs))

    def _series(self):
        buckets = defaultdict(list)
        for i, mol in enumerate(self.mols):
            charge = Chem.GetFormalCharge(mol)
            buckets[charge].append(i)
            scaffold = MurckoScaffoldSmiles(mol=mol)
            if scaffold:
                buckets[charge, scaffold].append(i)
        # Reuse both broader charge-class seeds and more specific scaffold
        # seeds. Never spend a many-molecule search on a single pair.
        groups = list(dict.fromkeys(tuple(ids) for ids in buckets.values() if len(ids) >= 3))

        def seed(ids):
            mols = [self.mols[i] for i in ids]
            core = fmcs(mols, self.timeout)
            if core.numAtoms >= 3 and all(m.HasSubstructMatch(core.queryMol) for m in mols):
                return core.numAtoms, core.smartsString
            return None

        for ids, result in zip(groups, self.executor.map(seed, groups)):
            if result:
                self.stats["series_seeds"] += 1
                charge = Chem.GetFormalCharge(self.mols[ids[0]])
                self._seeds[charge][result] = Chem.MolFromSmarts(result[1])
                for i in ids:
                    self.groups[i].append(result)

    def _pair(self, job):
        pair, gpu_smarts = job
        i, j = pair
        a, b = self.graphs[i], self.graphs[j]
        if gpu_smarts:
            opts = mappings(a, b, gpu_smarts)
            if opts:
                return Result(opts, "gpu_checked")
        seeds = sorted(set(self.groups[i]).intersection(self.groups[j]), reverse=True)
        seed = seeds[0][1] if seeds else ""
        mols = [a.mol, b.mol]

        def attempt(table, initial, retry=False):
            r = fmcs(table, self.timeout, initial)
            opts = mappings(a, b, r.smartsString)
            method = "seeded" if initial else "unseeded"
            if retry:
                method = "retry_" + method
            if not opts and r.smartsString:
                retry = True
                opts = _recover(a, b, r.smartsString)
                if opts:
                    method = "recovered"
            return Result(opts, method, retry, r.canceled, r.canceled)

        first = attempt(mols, seed)
        upper = sum((a.counts & b.counts).values())
        weak = first.size < 0.72 * upper or (
            seeds and first.size == seeds[0][0] and upper >= first.size + 4
        )
        if self.mode != "adaptive" or not (first.timeout or (seed and (not first.options or weak))):
            return first
        # For an expensive unseeded search try the other molecule order.
        # For a timed-out seed prefer a different valid series seed.
        second_seed = seeds[1][1] if first.timeout and len(seeds) > 1 else ""
        second = attempt(mols if seed else mols[::-1], second_seed, True)
        best = max((first, second), key=lambda r: (r.size, not r.timeout))
        return replace(best, retried=True, any_timeout=first.timeout or second.timeout)

    def evaluate(self, pairs: Iterable[Pair]):
        todo = sorted(set(pairs) - self.results.keys())
        if not todo:
            return
        gpu = {}
        if self.gpu is not None:
            gpu = self.gpu.search(self.mols, todo, timeout=self.timeout)
            self.stats["gpu_requested"] += len(todo)
            if self.gpu.event:
                self.stats[self.gpu.event] = 1
        canceled = getattr(gpu, "timeouts", set())
        for pair, result in zip(
            todo, self.executor.map(self._pair, ((p, gpu.get(p)) for p in todo))
        ):
            if pair in canceled:
                result = replace(result, any_timeout=True)
            if self.gpu is not None and result.method != "gpu_checked":
                self.stats["gpu_fallback_pairs"] += 1
            self.stats[result.method] += 1
            self.stats["retried"] += int(result.retried)
            self.stats["pairs_with_timeout"] += int(result.any_timeout)
            self.stats["adopted_timeouts"] += int(result.timeout and bool(result.options))
            self.results[pair] = result
        self.stats["unique_pairs"] = len(self.results)


def placement_options(a: Graph, b: Graph, timeout: int) -> tuple[Mapping, ...]:
    """Relax fusion and substitution at stereocenters only for a pose anchor.

    An entire ring may be shared with part of a fused system. These mappings
    are never put in the RBFE mapping cache. Generated 3D stereo is rechecked.
    """
    params = rdFMCS.MCSParameters()
    params.Timeout = timeout
    params.AtomCompareParameters.MatchFormalCharge = True
    params.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    for p in (params.AtomCompareParameters, params.BondCompareParameters):
        p.RingMatchesRingOnly = p.CompleteRingsOnly = True
    params.BondCompareParameters.MatchStereo = True
    r = _find_mcs([a.mol, b.mol], params)
    if r.numAtoms < 3:
        return ()
    q = r.queryMol
    variants = {}
    for left, right in product(*(symmetry_matches(g.mol, q, g.terminals) for g in (a, b))):
        if any(a.labels[i][:3] != b.labels[j][:3] for i, j in zip(left, right)):
            continue
        option = tuple(sorted(zip(left, right)))
        variants[option] = sum(abs(len(a.neighbors[i]) - len(b.neighbors[j])) for i, j in option)
    return tuple(sorted(variants, key=lambda m: (variants[m], m)))
