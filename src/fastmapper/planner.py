"""Plan transformations using one consistent protein-frame pose per ligand."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import ceil, exp
from time import perf_counter

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from . import network
from .atoms import heavy_view, identity
from .inputs import Series
from .mcs import Pair, Search, placement_options
from .pose import Pocket, assess_pose, extend_anchor, generate_poses


@dataclass(frozen=True)
class Settings:
    backend: str = "cpu"
    workers: int = 1
    timeout: int = 1
    neighbors: int = 8
    rounds: int = 3
    conformers: int = 8
    seed: int = 42
    budget: int | None = None
    tree_only: bool = False
    min_core: int = 5
    min_fraction: float = 0.55
    max_changes: int = 12
    max_rmsd: float = 1.2
    max_distance: float = 2.5
    max_clashes: int = 0
    allow_undefined_stereo: bool = False

    intermediates: str = "auto"
    max_intermediates_per_path: int = 2
    hard_quality: float = 0.45
    min_improvement: float = 0.10
    gpu_batch_timeout: float = 60

    def __post_init__(self):
        if self.intermediates not in {
            "off",
            "bridge",
            "auto",
        } or self.max_intermediates_per_path not in (1, 2):
            raise ValueError("Unknown intermediate mode or invalid path length")
        if not 0 <= self.hard_quality <= 1 or not 0 < self.min_improvement <= 1:
            raise ValueError("hard-quality must be in [0,1] and min-improvement in (0,1]")
        if (
            self.workers > 1024
            or self.conformers > 10000
            or self.rounds > 30
            or self.timeout > 2147483647
        ):
            raise ValueError(
                "Maximum workers 1024, conformers 10000, rounds 30 and timeout 2147483647"
            )

        if self.backend not in {"cpu", "gpu"}:
            raise ValueError("Unknown backend")
        if not 0 < self.gpu_batch_timeout < float("inf"):
            raise ValueError("gpu-batch-timeout must be positive and finite")
        if min(self.workers, self.timeout, self.neighbors, self.conformers) < 1:
            raise ValueError("workers, timeout, neighbors, conformers must be positive")
        if min(self.rounds, self.max_clashes, self.max_changes, self.seed) < 0:
            raise ValueError("rounds, max-clashes, max-changes and seed cannot be negative")
        if self.budget is not None and self.budget < 0:
            raise ValueError("budget cannot be negative")
        if self.budget is not None and self.tree_only:
            raise ValueError("Choose either budget or tree-only")
        if not 0 < self.min_fraction <= 1 or self.min_core < 3:
            raise ValueError("min-fraction must be in (0,1] and min-core at least 3")
        if not all(0 < x < float("inf") for x in (self.max_rmsd, self.max_distance)):
            raise ValueError("max-rmsd and max-distance must be positive and finite")


@dataclass
class Plan:
    poses: dict[int, Chem.Mol]
    metrics: dict[int, dict]
    candidates: dict[Pair, dict]
    selected: list[Pair]
    components: list[list[int]]
    stats: dict
    times: dict
    series: Series
    intermediates: dict


def _pair(i, j):
    return (i, j) if i < j else (j, i)


def _place(
    series: Series, pocket: Pocket, search: Search, cfg: Settings, initial: dict[Pair, float]
):
    mols, ref = series.mols, series.ref
    alternatives = {}
    poses = {ref: mols[ref]}
    metrics = {ref: {"source": "reference", **assess_pose(mols[ref], pocket)}}

    def acceptable(i):
        return (
            i in poses
            and metrics[i]["clashes"] <= cfg.max_clashes
            and metrics[i].get("converged", True)
        )

    def attempt(job):
        i, template = job
        result = search.results[_pair(i, template)]
        opts = result.options
        if i > template:
            opts = [tuple((b, a) for a, b in opt) for opt in opts]
        source = "strict"
        # This tolerance is for anchoring only, never for the RBFE edge.
        minimum = max(cfg.min_core, ceil(0.40 * mols[i].GetNumAtoms()))
        if result.size < minimum and template == ref:
            opts = placement_options(search.graphs[i], search.graphs[ref], cfg.timeout)
            source = "placement_only"
        info = {"template": series.ids[template], "source": source}
        if not opts or len(opts[0]) < minimum:
            return i, None, dict(info, reason="insufficient_anchor")
        extended = extend_anchor(mols[i], poses[template], opts)
        for anchors in [extended, opts] if extended is not opts else [opts]:
            try:
                proposals = generate_poses(
                    mols[i],
                    poses[template],
                    anchors,
                    pocket,
                    num_confs=cfg.conformers,
                    seed=(cfg.seed + i * 1009 + template * 9176) % 2147483647,
                )
                if anchors is not opts:
                    info["distal_ring_restraints"] = True
                return i, proposals, info
            except (ValueError, RuntimeError) as e:
                if anchors is opts:
                    return i, None, dict(info, reason="pose_failed", detail=str(e))

    def run(jobs):
        for i, proposals, info in search.executor.map(attempt, jobs):
            if not proposals:
                metrics.setdefault(i, info)
                continue
            pose, scores = proposals[0]
            info = {**info, **scores}
            if i not in poses or (not info["converged"], info["clashes"], info["overlap_sq"]) < (
                not metrics[i]["converged"],
                metrics[i]["clashes"],
                metrics[i]["overlap_sq"],
            ):
                poses[i], metrics[i] = pose, info
                alternatives[i] = [
                    (p, {**info, **m})
                    for p, m in proposals
                    if m["clashes"] <= cfg.max_clashes and m["converged"]
                ]

    run((i, ref) for i in range(len(mols)) if i != ref)
    # Recover difficult ligands from a close, already positioned neighbor.
    tried = defaultdict(set)
    for _ in range(cfg.rounds):
        choices = defaultdict(list)
        for (i, j), sim in initial.items():
            if acceptable(i) == acceptable(j):
                continue
            child, parent = (j, i) if acceptable(i) else (i, j)
            if child == ref or parent == ref or parent in tried[child]:
                continue
            if parent in series.undefined and not cfg.allow_undefined_stereo:
                continue
            size = search.results[i, j].size
            if size >= cfg.min_core:
                choices[child].append((size, sim, -parent))
        if not choices:
            break
        jobs = [(child, -max(candidates)[-1]) for child, candidates in choices.items()]
        for i, j in jobs:
            tried[i].add(j)
        run(jobs)
    for i, info in metrics.items():
        if i in series.undefined:
            info["undefined_stereo"] = True
            if not cfg.allow_undefined_stereo:
                info.setdefault("reason", "undefined_stereo")
        if i in poses and info["clashes"] > cfg.max_clashes:
            info["reason"] = "receptor_clash"
        elif not info.get("converged", True):
            info["reason"] = "minimization_failed"
        info["eligible"] = "reason" not in info
    _orient(poses, metrics, alternatives, search, initial, cfg)
    for i in series.undefined:
        metrics[i]["undefined_stereo"] = True
    for i, notes in series.stereo_notes.items():
        metrics[i].update(notes)
    return poses, metrics


def _geometry(options, a, b, cfg):
    """Pick a symmetry alternative in the fixed frame, without rigid fitting."""
    left, right = np.asarray(options).transpose(2, 0, 1)
    d2 = np.square(a[left] - b[right]).sum(axis=2)
    rms, peak = np.sqrt(d2.mean(axis=1)), np.sqrt(d2.max(axis=1))
    bad = (rms > cfg.max_rmsd) | (peak > cfg.max_distance)
    rank = int(np.lexsort((peak, rms, bad))[0])
    return options[rank], float(rms[rank]), float(peak[rank]), bool(bad[rank])


def _intact_rings(graph, atoms):
    # A complete ring can still be part of a truncated fused ring system.
    # No alchemical boundary may cross a ring bond.
    return all(n in atoms or not graph.bonds[i, n][1] for i in atoms for n in graph.neighbors[i])


def _assess(pair, sim, search, cfg, metrics, xyz):
    i, j = pair
    r = search.results[pair]
    na, nb = (search.mols[x].GetNumAtoms() for x in pair)
    coverage = r.size / max(na, nb)
    changes = na + nb - 2 * r.size
    row = {
        "similarity": sim,
        "core_atoms": r.size,
        "coverage": coverage,
        "changes": changes,
        "method": r.method,
        "retried": r.retried,
        "timeout": r.timeout,
        "any_timeout": r.any_timeout,
    }
    if not (metrics[i]["eligible"] and metrics[j]["eligible"]):
        return dict(row, reason="ineligible_pose")
    if not r.options:
        return dict(row, reason="no_valid_core")
    if r.size < cfg.min_core or coverage < cfg.min_fraction:
        return dict(row, reason="small_core")
    if changes > cfg.max_changes:
        return dict(row, reason="too_many_changes")
    options = [
        m
        for m in r.options
        if _intact_rings(search.graphs[i], {x for x, _ in m})
        and _intact_rings(search.graphs[j], {y for _, y in m})
    ]
    if not options:
        return dict(row, reason="partial_ring_system")
    from .mcs import optimize_terminals

    options = optimize_terminals(
        search.graphs[i], search.graphs[j], options, xyz[i], xyz[j], cfg.max_distance
    )
    mapping, rms, peak, bad = _geometry(options, xyz[i], xyz[j], cfg)
    row.update(rmsd=rms, max_distance=peak)
    if bad:
        return dict(row, reason="poor_3d_overlap")
    penalty = 0.055 * changes + 0.5 * rms**2 + 0.10 * peak + 0.25 * r.timeout
    for x in pair:
        m = metrics[x]
        penalty += 0.4 * m["clashes"] + 0.08 * m["overlap_sq"]
    quality = coverage * (0.65 + 0.35 * sim) * exp(-penalty)
    return dict(row, mapping=mapping, quality=max(1e-12, quality), reason="eligible")


def plan(series: Series, pocket: Pocket, cfg: Settings) -> Plan:
    start = perf_counter()
    mols, ref = series.mols, series.ref
    n = len(mols)
    candidates, quality = {}, {}
    initial = network.neighbors(mols, cfg.neighbors)
    with (
        ThreadPoolExecutor(cfg.workers) as pool,
        closing(
            Search(
                mols,
                cfg.timeout,
                pool,
                backend=cfg.backend,
                gpu_batch_timeout=cfg.gpu_batch_timeout,
            )
        ) as search,
    ):
        anchors = {_pair(i, ref) for i in range(n) if i != ref}
        search.evaluate(initial.keys() | anchors)
        after_search = perf_counter()
        poses, metrics = _place(series, pocket, search, cfg, initial)
        after_poses = perf_counter()
        xyz = {i: pose.GetConformer().GetPositions() for i, pose in poses.items()}

        def add(pairs):
            search.evaluate(pairs)
            for pair, sim in pairs.items():
                row = _assess(pair, sim, search, cfg, metrics, xyz)
                candidates[pair] = row
                if "quality" in row:
                    quality[pair] = row["quality"]

        add(initial)
        usable = [i for i in range(n) if metrics[i]["eligible"]]
        indices = {i: k for k, i in enumerate(usable)}
        subset = [mols[i] for i in usable]
        for step in range(cfg.rounds):
            groups = network.components(len(usable), ((indices[i], indices[j]) for i, j in quality))
            seen = {
                (indices[i], indices[j]) for i, j in candidates if i in indices and j in indices
            }
            more = network.bridge_candidates(subset, groups, seen, k=2 ** (step + 1))
            if not more:
                break
            add({(usable[i], usable[j]): s for (i, j), s in more.items()})
        groups = network.components(n, quality)
        minimum = n - len(groups)
        budget = cfg.budget if cfg.budget is not None else minimum + ceil(minimum * 0.25)
        if not cfg.tree_only and len(quality) < budget and cfg.rounds and len(usable) > 2:
            # One extra sparse pass for cycles even if the graph is connected.
            extra = network.neighbors(subset, cfg.neighbors + 2)
            add(
                {
                    (usable[i], usable[j]): s
                    for (i, j), s in extra.items()
                    if (usable[i], usable[j]) not in candidates
                }
            )
        minimum = n - len(network.components(n, quality))
        if cfg.tree_only:
            budget = minimum
        elif cfg.budget is None:
            budget = minimum + ceil(minimum * 0.25)
        selected = network.select_edges(n, quality, budget)
        before_helpers = perf_counter()
        series, poses, metrics, candidates, selected, audit = _augment(
            series, pocket, search, cfg, poses, metrics, candidates, quality, selected, budget
        )
        n = len(series.ids)
        groups = network.components(n, selected)
        end = perf_counter()
        stats = dict(
            search.stats,
            initial_candidates=len(initial),
            candidates=len(candidates),
            eligible_edges=sum("quality" in row for row in candidates.values()),
            intermediates=len(audit["accepted"]),
            selected=len(selected),
            budget=budget,
            components=len(groups),
            cycles=len(selected) - n + len(groups),
        )
        if search.gpu is not None and search.gpu.failure:
            stats["gpu_fallback_reason"] = search.gpu.failure
        times = {
            "initial_search": after_search - start,
            "poses": after_poses - after_search,
            "refinement_and_network": before_helpers - after_poses,
            "intermediates": end - before_helpers,
            "total": end - start,
        }
        return Plan(poses, metrics, candidates, selected, groups, stats, times, series, audit)


def _orient(poses, metrics, alternatives, search, pairs, cfg):
    """Bounded coordinate descent over the ligand poses in the receptor frame."""
    flexible = {i for i, opts in alternatives.items() if len(opts) > 1 and metrics[i]["eligible"]}
    if not flexible:
        return
    incident = defaultdict(list)
    for pair in pairs:
        i, j = pair
        if (i in flexible or j in flexible) and all(metrics[x]["eligible"] for x in pair):
            incident[i].append(pair)
            incident[j].append(pair)
    xyz = {i: m.GetConformer().GetPositions() for i, m in poses.items()}
    cache = {}
    for _ in range(3):
        changed = False
        for i in sorted(flexible):
            current = poses[i]
            best = None
            for pose, info in alternatives[i]:
                poses[i] = pose
                metrics[i] = {**info, "eligible": True}
                xyz[i] = pose.GetConformer().GetPositions()
                valid = []
                for pair in incident[i]:
                    key = pair, tuple(id(poses[x]) for x in pair)
                    if key not in cache:
                        cache[key] = _assess(pair, pairs[pair], search, cfg, metrics, xyz).get(
                            "quality", 0
                        )
                    if cache[key]:
                        valid.append(cache[key])
                # Penalize strain relative to the best relaxed candidate for this ligand.
                score = (
                    len(valid),
                    sum(valid) - 0.02 * info.get("pose_penalty", 0),
                    -info["overlap_sq"],
                )
                if best is None or score > best[0]:
                    best = (score, pose, metrics[i], xyz[i])
            _, poses[i], metrics[i], xyz[i] = best
            changed |= poses[i] is not current
        if not changed:
            break


def _helper_poses(series, parent_pairs, search, poses, metrics, pocket, cfg):
    """Try the largest anchor from the proposed parents, then the reference."""

    def attempt(i):
        refs = {x for pair in parent_pairs[i] for x in pair}
        templates = sorted(refs, key=lambda j: (-search.results[j, i].size, j))
        if series.ref not in refs:
            templates.append(series.ref)
        why = "insufficient_anchor"
        for j in templates[:2] + ([series.ref] if series.ref not in templates[:2] else []):
            if not metrics[j]["eligible"]:
                continue
            result = search.results[j, i]
            if result.size < max(cfg.min_core, ceil(0.4 * search.mols[i].GetNumAtoms())):
                continue
            opts = [tuple((b, a) for a, b in opt) for opt in result.options]
            try:
                candidates = generate_poses(
                    search.mols[i],
                    poses[j],
                    opts,
                    pocket,
                    num_confs=cfg.conformers,
                    seed=(cfg.seed + 1009 * i + 9176 * j) % 2147483647,
                )
            except (ValueError, RuntimeError):
                why = "pose_failed"
                continue
            usable = [
                (p, dict(info, source="intermediate", template=series.ids[j], eligible=True))
                for p, info in candidates
                if info["converged"] and info["clashes"] <= cfg.max_clashes
            ]
            if usable:
                return i, usable, None
            why = "clash_or_minimization"
        return i, [], why

    alternatives = {}
    # No helper may depend on another helper's unvalidated pose.
    for i, choices, reason in search.executor.map(attempt, sorted(parent_pairs)):
        if choices:
            alternatives[i] = choices
            poses[i], metrics[i] = choices[0]
        else:
            metrics[i] = {"eligible": False, "reason": reason, "source": "intermediate"}
    return alternatives


def _possible(search, i, j, cfg):
    """Conservative upper bound before calling FMCS on speculative helper edges."""
    a, b = search.graphs[i], search.graphs[j]
    upper = sum((a.counts & b.counts).values())
    na, nb = len(a.labels), len(b.labels)
    return (
        upper >= cfg.min_core
        and upper / max(na, nb) >= cfg.min_fraction
        and na + nb - 2 * upper <= cfg.max_changes
    )


def _augment(series, pocket, search, cfg, poses, metrics, candidates, quality, selected, budget):
    from .intermediates import choose, suggest

    n = len(series.ids)
    groups = network.components(n, selected)
    audit = {
        "original_count": n,
        "components_before": len(groups),
        "generated": 0,
        "accepted": [],
        "decisions": [],
    }
    if cfg.intermediates == "off" or cfg.tree_only or budget <= n - len(groups):
        audit["skipped"] = "disabled" if cfg.intermediates == "off" else "no_extra_budget"
        return series, poses, metrics, candidates, selected, audit
    eligible = {i for i in range(n) if metrics[i]["eligible"]}
    parents = {}
    for pair, row in candidates.items():
        opts = search.results[pair].options
        if opts:
            parents[pair] = {"mapping": opts[0], **row}
    proposed = suggest(series.mols, groups, parents, selected, cfg, eligible)
    ids = series.ids.copy()
    existing = {identity(m) for m in series.mols}
    occupied = set(ids) | set(series.aliases)
    helpers = []
    sources = {}
    for smi, pairs in sorted(proposed.items()):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or any(
            s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)
        ):
            continue
        if identity(mol) in existing:
            continue
        valid = {
            pair
            for pair in pairs
            if all(
                j in eligible and Chem.GetFormalCharge(mol) == Chem.GetFormalCharge(series.mols[j])
                for j in pair
            )
        }
        if not valid:
            continue
        existing.add(identity(mol))
        name = "FM_INT_" + sha256(smi.encode()).hexdigest()[:16]
        while name in occupied:
            name += "_"
        occupied.add(name)
        mol = heavy_view(mol)
        mol.SetProp("_Name", name)
        sources[len(ids)] = valid
        ids.append(name)
        helpers.append(mol)
    if not helpers:
        return series, poses, metrics, candidates, selected, audit

    search.extend(helpers)
    audit["generated"] = len(helpers)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    fps = generator.GetFingerprints(search.mols)
    extra = {}
    family = defaultdict(list)
    for i, pairs in sources.items():
        for pair in pairs:
            family[pair].append(i)
        targets = {j for pair in pairs for j in pair}
        comparable = sorted(
            j
            for j in eligible
            if Chem.GetFormalCharge(search.mols[i]) == Chem.GetFormalCharge(search.mols[j])
        )
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in comparable])
        sim = dict(zip(comparable, sims))
        targets.update(sorted(sim, key=lambda j: -sim[j])[: cfg.neighbors])
        for j in sorted(targets):
            if _possible(search, j, i, cfg):
                extra[j, i] = sim[j]
    search.evaluate(extra.keys())
    # Delay the costly conformer step until a complete topological route exists.
    reachable = defaultdict(set)
    for j, i in extra:
        size = search.results[j, i].size
        na, nb = (search.mols[x].GetNumAtoms() for x in (i, j))
        if (
            size >= cfg.min_core
            and size / max(na, nb) >= cfg.min_fraction
            and na + nb - 2 * size <= cfg.max_changes
        ):
            reachable[i].add(j)
    labels = {i: k for k, g in enumerate(groups) for i in g}

    def useful(i):
        if len({labels[j] for j in reachable[i]}) >= 2:
            return True
        return cfg.intermediates == "auto" and any(
            p in selected and quality[p] < cfg.hard_quality and set(p) <= reachable[i]
            for p in sources[i]
        )

    keep_for_pose = {i for i in sources if useful(i)}
    if cfg.max_intermediates_per_path == 2:
        for (u, v), family_ids in family.items():
            for i, j in combinations(family_ids, 2):
                if (
                    (u in reachable[i] and v in reachable[j])
                    or (u in reachable[j] and v in reachable[i])
                ) and _possible(search, i, j, cfg):
                    keep_for_pose.update((i, j))
    audit["pose_candidates"] = len(keep_for_pose)
    for i in sources.keys() - keep_for_pose:
        metrics[i] = {"eligible": False, "reason": "no_topological_route", "source": "intermediate"}
    # Include reference and parent MCS for placement, even if unsuitable as edges.
    search.evaluate(
        {
            (j, i)
            for i in keep_for_pose
            for j in {series.ref} | {x for pair in sources[i] for x in pair}
        }
    )
    choices = _helper_poses(
        series, {i: sources[i] for i in keep_for_pose}, search, poses, metrics, pocket, cfg
    )
    _orient(poses, metrics, choices, search, extra, cfg)
    xyz = {i: p.GetConformer().GetPositions() for i, p in poses.items()}

    def assess(pairs):
        for pair, sim in pairs.items():
            row = _assess(pair, sim, search, cfg, metrics, xyz)
            candidates[pair] = row
            if "quality" in row:
                quality[pair] = row["quality"]

    assess(extra)
    selected, decisions = choose(n, quality, sources, budget, cfg)
    if cfg.max_intermediates_per_path == 2:
        # Restrict the more expensive second pass to unresolved parent gaps.
        graph_groups = network.components(len(ids), selected)
        label = {i: k for k, g in enumerate(graph_groups) for i in g}
        second = {}
        for (u, v), family_ids in family.items():
            if label[u] == label[v] and not (
                cfg.intermediates == "auto"
                and (u, v) in selected
                and quality[u, v] < cfg.hard_quality
            ):
                continue
            for i, j in combinations(sorted(family_ids), 2):
                if (
                    ((u, i) in quality and (v, j) in quality)
                    or ((u, j) in quality and (v, i) in quality)
                ) and _possible(search, i, j, cfg):
                    second[i, j] = DataStructs.TanimotoSimilarity(fps[i], fps[j])
        if second:
            search.evaluate(second)
            assess(second)
            selected, decisions = choose(n, quality, sources, budget, cfg)

    retained = sorted({x for pair in selected for x in pair if x >= n})
    audit["decisions"] = [{**d, "path": [ids[i] for i in d["path"]]} for d in decisions]
    audit["rejected_edges"] = dict(
        Counter(r["reason"] for (i, j), r in candidates.items() if j >= n and "quality" not in r)
    )
    audit["rejected_poses"] = dict(
        Counter(metrics[i]["reason"] for i in sources if not metrics[i]["eligible"])
    )
    for i in retained:
        audit["accepted"].append(
            {
                "id": ids[i],
                "smiles": identity(search.mols[i]),
                "parents": [[ids[a], ids[b]] for a, b in sorted(sources[i])],
            }
        )
    keep = list(range(n)) + retained
    index = {old: new for new, old in enumerate(keep)}
    expanded = Series(
        [ids[i] for i in keep],
        [search.mols[i] for i in keep],
        series.ref,
        series.aliases,
        series.undefined,
        series.stereo_notes,
    )
    return (
        expanded,
        {index[i]: p for i, p in poses.items() if i in index},
        {index[i]: metrics[i] for i in keep},
        {
            (index[i], index[j]): row
            for (i, j), row in candidates.items()
            if i in index and j in index
        },
        [(index[i], index[j]) for i, j in selected],
        audit,
    )
