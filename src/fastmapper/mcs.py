"""Series seeding, batched MCS and chemically checked symmetry alternatives."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import Executor
from dataclasses import dataclass
from itertools import product

from rdkit import Chem
from rdkit.Chem import rdFMCS
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

Pair = tuple[int, int]
Mapping = tuple[Pair, ...]


def fmcs(mols: list[Chem.Mol], timeout: int, seed: str = "", *, chiral: bool = False):
    params = rdFMCS.MCSParameters()
    params.Timeout = timeout
    params.InitialSeed = seed
    params.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    atoms = params.AtomCompareParameters
    atoms.MatchFormalCharge = True
    # The FMCS chiral flag can truncate identical fused rings. Check stereo
    # against matched neighbors in _stereo_ok, including E/Z priority changes.
    atoms.MatchChiralTag = chiral
    atoms.RingMatchesRingOnly = atoms.CompleteRingsOnly = True
    bonds = params.BondCompareParameters
    bonds.RingMatchesRingOnly = bonds.CompleteRingsOnly = True
    bonds.MatchFusedRings = bonds.MatchFusedRingsStrict = True
    return rdFMCS.FindMCS(mols, params)


class Graph:
    """Index atom labels, local stereochemistry and bonds once per input."""

    def __init__(self, mol: Chem.Mol):
        self.mol = mol
        self.labels = []
        self.neighbors = []
        self.stereo = {}
        self.bonds = {}
        self.double = {}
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
            tag = atom.GetChiralTag()
            if tag in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                self.stereo[i] = tag
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            self.bonds[i, j] = self.bonds[j, i] = (
                bond.GetBondType(),
                rings.NumBondRings(bond.GetIdx()),
            )
            if bond.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE):
                a, b = bond.GetStereoAtoms()
                z = bond.GetStereo() == Chem.BondStereo.STEREOZ
                self.double[i, j] = (a, b, z)
                self.double[j, i] = (b, a, z)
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
                signature = tuple(sorted(self.labels[x] for x in system))
                for atom_label in signature:
                    counts[atom_label, signature] += 1
        return counts


def _odd_permutation(order: list[int]) -> bool:
    return sum(a > b for i, a in enumerate(order) for b in order[i + 1 :]) % 2 == 1


def _stereo_ok(a: Graph, b: Graph, match: dict[int, int]) -> bool:
    # RDKit MCS SMARTS alone can omit chiral constraints. Compare relative to
    # the matched neighbor order, since CIP labels can change on substitution.
    if not (a.stereo or b.stereo or a.double or b.double):
        return True
    for i, j in match.items():
        if (i in a.stereo) != (j in b.stereo):
            return False
        if i in a.stereo:
            src = a.neighbors[i]
            dst = b.neighbors[j]
            if len(src) != len(dst):
                return False
            order = [dst.index(match[n]) if n in match else -1 for n in src]
            if order.count(-1) > 1:
                return False
            if -1 in order:
                order[order.index(-1)] = next(x for x in range(len(dst)) if x not in order)
            if (a.stereo[i] != b.stereo[j]) != _odd_permutation(order):
                return False
    for (i, j), (left, right, z) in a.double.items():
        if i >= j or i not in match or j not in match:
            continue
        other = b.double.get((match[i], match[j]))
        if not other:
            return False
        a1, b1, z1 = other
        x = next((n for n in a.neighbors[i] if n != j and n in match), None)
        y = next((n for n in a.neighbors[j] if n != i and n in match), None)
        if x is None or y is None:
            return False
        if z ^ z1 ^ (x != left) ^ (match[x] != a1) ^ (y != right) ^ (match[y] != b1):
            return False
    mapped = set(match.values())
    return sum(i in match and j in match for i, j in a.double) == sum(
        i in mapped and j in mapped for i, j in b.double
    )


def _embeddings(graph: Graph, query: Chem.Mol, ring_atoms, edges):
    # Build an induced subgraph signature. Reject broken rings even when
    # the candidate came from a relaxed GPU search or an imperfect seed.
    hits = graph.mol.GetSubstructMatches(query, uniquify=False, maxMatches=24)
    for hit in hits:
        if any(bool(graph.labels[i][3]) != ring for i, ring in zip(hit, ring_atoms)):
            continue
        subset = set(hit)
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
        if mapping in variants or not _stereo_ok(a, b, dict(mapping)):
            continue
        # Prefer similar substitution patterns for the first embedding.
        variants[mapping] = sum(abs(len(a.neighbors[i]) - len(b.neighbors[j])) for i, j in mapping)
    return tuple(sorted(variants, key=lambda m: (variants[m], m)))


@dataclass(frozen=True)
class Result:
    options: tuple[Mapping, ...]
    method: str
    retried: bool = False
    timeout: bool = False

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
    ):
        self.mols = mols
        self.graphs = [Graph(m) for m in mols]
        self.timeout = timeout
        self.executor = executor
        self.backend = backend
        self.mode = mode
        self.results: dict[Pair, Result] = {}
        self.stats = Counter()
        self.groups = [[] for _ in mols]
        if mode != "unseeded":
            self._series()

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
        r = fmcs(mols, self.timeout, seed)
        options = mappings(a, b, r.smartsString)
        first = Result(options, "seeded" if seed else "unseeded", timeout=r.canceled)
        upper = sum((a.counts & b.counts).values())
        weak = first.size < 0.72 * upper or (
            seeds and first.size == seeds[0][0] and upper >= first.size + 4
        )
        stereo_retry = not options and bool(a.stereo or b.stereo)
        if not (stereo_retry or (self.mode == "adaptive" and (r.canceled or (seed and weak)))):
            return first
        # For an expensive unseeded search try the other molecule order.
        # For a timed-out seed prefer a different valid series seed.
        second_seed = seeds[1][1] if r.canceled and len(seeds) > 1 else ""
        if stereo_retry:
            # Avoid constraining the retry to the same incompatible center.
            # Prefer a broad core that doesn't contain a chiral atom.
            for _, candidate in reversed(seeds):
                q = Chem.MolFromSmarts(candidate)
                if all(g.stereo.keys().isdisjoint(g.mol.GetSubstructMatch(q)) for g in (a, b)):
                    second_seed = candidate
                    break
            retry = fmcs(mols, self.timeout, second_seed, chiral=True)
        else:
            retry = fmcs(mols if seed else mols[::-1], self.timeout, second_seed)
        other = mappings(a, b, retry.smartsString)
        if other and (not options or len(other[0]) > first.size):
            options = other
            method = "retry_seeded" if second_seed else "retry_unseeded"
        else:
            method = first.method
        return Result(options, method, True, r.canceled or retry.canceled)

    def evaluate(self, pairs: Iterable[Pair]):
        todo = sorted(set(pairs) - self.results.keys())
        if not todo:
            return
        gpu = {}
        if self.backend == "gpu":
            from .gpu import gpu_search

            gpu = gpu_search(self.mols, todo, timeout=self.timeout)
            self.stats["gpu_requested"] += len(todo)
        for pair, result in zip(
            todo, self.executor.map(self._pair, ((p, gpu.get(p)) for p in todo))
        ):
            self.stats[result.method] += 1
            self.stats["retried"] += int(result.retried)
            self.stats["pairs_with_timeout"] += int(result.timeout)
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
    r = rdFMCS.FindMCS([a.mol, b.mol], params)
    if r.numAtoms < 3:
        return ()
    q = r.queryMol
    variants = {}
    for left, right in product(
        *(g.mol.GetSubstructMatches(q, uniquify=False, maxMatches=24) for g in (a, b))
    ):
        if any(a.labels[i][:3] != b.labels[j][:3] for i, j in zip(left, right)):
            continue
        option = tuple(sorted(zip(left, right)))
        variants[option] = sum(abs(len(a.neighbors[i]) - len(b.neighbors[j])) for i, j in option)
    return tuple(sorted(variants, key=lambda m: (variants[m], m)))
