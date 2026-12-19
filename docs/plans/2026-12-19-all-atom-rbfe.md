# All-atom RBFE preparation

Status: In progress

Refs: [PR 1 review](https://github.com/ytworks/FastMapper/pull/1#issuecomment-7862351378),
[IMERGE-FEP](https://pmc.ncbi.nlm.nih.gov/articles/PMC11891892/),
[PairMap](https://pmc.ncbi.nlm.nih.gov/articles/PMC11776053/).

## Context

The 0.1 network disconnected p38 into four groups and HIF2α into eight.
One hand-picked additional ligand per target reduced those counts to two and six
at the same budgets. A missing stereo-safe core and terminal atom permutations
can also hide useful direct transformations. Engine inputs require explicit H.

## Approach

1. Reproduce and fix the 14 review findings. Recover smaller connected strict
   cores, preserve genuine stereo and resolve symmetry in the receptor frame.
2. Keep a full molecular graph and a heavy search view. Write all hydrogens,
   both mappings and both complements with explicit zero-based index semantics.
3. After sparse direct search, try recombinations and capped deletions on up to
   eight boundary pairs per component, at most 16 candidates per pair. Connect
   components before replacing difficult edges. Try one helper before two.
4. Freeze the original budget. Only replace an edge scoring below 0.45 when
   the worst new edge gains at least 0.10 per helper. These are heuristics.
5. Provide a portable manifest and optional OpenFE and cuFEP adapters. Build
   both legs of every selected pair and smoke-test representative legs. Use
   native cuFEP only where the actual heavy mapping equals the planned one.

## Invariants

Preserve the supplied pose, one pose per ID, net charge, intact rings, stereo,
and the fixed total pair budget. Never count rejected intermediates as inputs.
Keep engine failures visible and prevent failed jobs from being launched.

## Verification

Test adversarial stereochemistry, symmetry, water and element parsing, timeout
accounting, destination safety, hydrogen-aware SDF/JSON round trips, intermediate
selection under tight budgets and engine mismatch rejection. Compare 0.1, off,
bridge and auto on the three OpenFF development series. Check 1,150 MCS pairs
separately from planning. Record real-device and engine validation separately.
