# RBFE preparation invariants

## Identity and pose transfer

- Match the reference by molecular structure and verify any explicit ID. Preserve
  protonation, isotopes and specified stereo. Keep duplicate ID errors distinct from
  aliases of a canonical structure.
- Preserve the reference heavy-atom coordinates and order. Use ångströms in the PDB
  frame. Each ligand has one pose shared by all its edges. Measure overlap directly
  in this frame. Re-fitting each pair hides placement errors.
- Preserve supplied hydrogen coordinates, isotopes and hydrogen-defined stereo in
  the full graph. Derive a fresh heavy view after changing connectivity or positions.
  Read the written SDF with `removeHs=False` for identity and indexing checks.
- Keep placement-only anchors separate from the transformation map. A relaxed
  scaffold or a distal ring across a changed linker can guide a pose. Neither can
  bypass strict correspondence checks.
- Recheck specified stereo after relaxation. Exclude failed or unconverged poses.
  Respect the configured clash limit and the explicit opt-in for undefined stereo.
  A record in `poses.sdf` alone does not establish eligibility.

## Mapping and speed

- Keep one-to-one connected heavy-atom maps. Check element, formal charge, isotope,
  aromaticity, bond order, ring membership, tetrahedral neighbor parity and E/Z
  geometry. Changing substituent priority can change a descriptor. Test the actual
  mapped neighbors. Reject any edge whose mapped boundary cuts a ring bond,
  including a fused ring system.
- Keep production search sparse. Reuse shared seeds and topology results, then
  expand candidates where needed. Cache topology separately from pose-dependent
  ranking. Check retry behavior on weak cores, failed matches and timeouts.
- Treat GPU results as candidates. Check them on CPU, preserving input-pair direction.
  Retry missing or invalid pair results with RDKit. Fail explicitly when the requested
  GPU backend cannot start. Bound each native batch in an isolated worker. If
  the initialized worker stalls or exits, warn, record why, retain completed
  chunks and process all remaining pairs on CPU. Report timeouts separately.
- A seed can constrain the solution. Compare usable mappings with an unseeded search
  before claiming equivalence. Exclude baseline timeouts and mutually empty results
  from nonempty agreement and report both counts separately.

## Network and files

- Compare ligands of equal net charge only. Maintain a maximum-quality spanning
  forest over eligible edges. For N unique ligands in C components, including isolates,
  the forest has N−C edges. An edge budget bounds transformations. Never relax
  chemistry or omit an isolate just to fill the budget or connect the graph.
- Preserve CLI outcomes. Exit 0 indicates connectivity, 3 a written partial graph
  and 2 an input or execution error. Keep existing outputs intact. Publish the
  complete staged result together.
- Freeze the total budget on the original forest before adding intermediates.
  Prioritize connectivity, then improve difficult edges. Include a helper only
  on a complete path. Apply the same chemistry and pose checks to every new edge.
- Write pair SDF records in A, B order, heavy atoms followed by explicit H. JSON
  indices are zero-based positions in these records. Mapped and unmapped atoms
  partition the heavy prefix and the entire record separately. Mapped H must
  share isotope and mapped parent. Keep IDs consistent across all formats.
- For each checked cycle, report retained atoms and mismatches. Zero retained atoms
  give no evidence of consistency. Atom-index consistency alone says nothing about
  free-energy closure.

## Engine preparation

- Keep SEQRES and segment boundaries through receptor export. Reject internal
  sequence gaps and geometric chain breaks before either engine. Warn when
  sequence verification is unavailable. Never infer a break from numbering alone.
- Never send provisional stereo to an engine. Validate topology, index
  partitions and supplied stereo even when a provisional pair is ineligible.
- Build complex and solvent systems for each selected pair. Only publish jobs
  with matching heavy pairs, consistent effective H maps, finite endpoint energies
  and checked per-ligand charges. Audit native cuFEP mappings without changing cuFEP.
- Preserve failed and pruned pair diagnostics. Refill from eligible alternatives
  within budget. Report residual components and excluded inputs for each engine.
- Report representative MD only on surviving ordinary and intermediate edges.
  If the tested pair was pruned, repeat both legs and endpoints on a survivor.
  Remove failed and pruned jobs before publication. Keep production runs separate.
- Preflight dependencies before setup. Publish each engine bundle atomically
  under its own OS lock. Restore missing shared charges only after checking
  the plan, settings and charge digest. Never overwrite existing shared files.

## Evidence

Describe a new cutoff or score as a project heuristic unless a cited method supports
that exact choice. Explain changes to defaults and track their effect on coverage.
In pose recovery benchmarks, withhold all nonreference coordinates until scoring,
exclude the supplied pose from the denominator and report missing or invalid poses.
Distinguish these results from independent validation of binding poses and ΔΔG.
