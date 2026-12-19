"""Plan transformations using one consistent protein-frame pose per ligand."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil, exp
from time import perf_counter

import numpy as np
from rdkit import Chem

from . import network
from .inputs import Series
from .mcs import Pair, Search, placement_options
from .pose import Pocket, assess_pose, extend_anchor, generate_pose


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

    def __post_init__(self):
        if self.backend not in {"cpu", "gpu"}:
            raise ValueError("Unknown backend")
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


def _pair(i, j):
    return (i, j) if i < j else (j, i)


def _place(
    series: Series, pocket: Pocket, search: Search, cfg: Settings, initial: dict[Pair, float]
):
    mols, ref = series.mols, series.ref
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
                pose, scores = generate_pose(
                    mols[i],
                    poses[template],
                    anchors,
                    pocket,
                    num_confs=cfg.conformers,
                    seed=(cfg.seed + i * 1009 + template * 9176) % 2147483647,
                )
                if anchors is not opts:
                    info["distal_ring_restraints"] = True
                return i, pose, {**info, **scores}
            except (ValueError, RuntimeError) as e:
                if anchors is opts:
                    return i, None, dict(info, reason="pose_failed", detail=str(e))

    def run(jobs):
        for i, pose, info in search.executor.map(attempt, jobs):
            if pose is None:
                metrics.setdefault(i, info)
            elif i not in poses or (info["clashes"], not info["converged"], info["overlap_sq"]) < (
                metrics[i]["clashes"],
                not metrics[i]["converged"],
                metrics[i]["overlap_sq"],
            ):
                poses[i], metrics[i] = pose, info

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
    with ThreadPoolExecutor(cfg.workers) as pool:
        search = Search(mols, cfg.timeout, pool, backend=cfg.backend)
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
        groups = network.components(n, selected)
        end = perf_counter()
        stats = dict(
            search.stats,
            initial_candidates=len(initial),
            candidates=len(candidates),
            eligible_edges=len(quality),
            selected=len(selected),
            budget=budget,
            components=len(groups),
            cycles=len(selected) - n + len(groups),
        )
        times = {
            "initial_search": after_search - start,
            "poses": after_poses - after_search,
            "refinement_and_network": end - after_poses,
            "total": end - start,
        }
        return Plan(poses, metrics, candidates, selected, groups, stats, times)
