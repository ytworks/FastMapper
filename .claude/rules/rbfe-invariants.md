# RBFE preparation invariants

## Identity and pose transfer

- Match the reference by molecular structure and verify any explicit ID. Preserve
  protonation, isotopes and specified stereo. Keep duplicate ID errors distinct from
  aliases of a canonical structure.
- Preserve the reference heavy-atom coordinates and order. Use ångströms in the PDB
  frame. Each ligand has one pose shared by all its edges. Measure overlap directly
  in this frame. Re-fitting each pair hides placement errors.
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
  GPU backend cannot run. Report partial CPU results and timeouts.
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
- Write pair SDF records in A, B order. JSON indices are zero-based positions in
  those heavy-atom records. On each side the mapped and unmapped lists partition
  all indices. Keep pair IDs and paths consistent across CSV, JSON and GraphML.
- For each checked cycle, report retained atoms and mismatches. Zero retained atoms
  give no evidence of consistency. Atom-index consistency alone says nothing about
  free-energy closure.

## Evidence

Describe a new cutoff or score as a project heuristic unless a cited method supports
that exact choice. Explain changes to defaults and track their effect on coverage.
In pose recovery benchmarks, withhold all nonreference coordinates until scoring,
exclude the supplied pose from the denominator and report missing or invalid poses.
Distinguish these results from independent validation of binding poses and ΔΔG.
