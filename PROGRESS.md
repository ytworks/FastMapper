# FastMapper progress

See the [log rules](.claude/rules/progress-log.md) and [archive](docs/progress/archive/change-log.md).

## Product

FastMapper prepares sparse RBFE networks from an ID/SMILES CSV, one bound reference
SDF and a receptor PDB. It aims to reduce the number of transformations while keeping
chemical correspondence, pocket fit and enough redundant paths for diagnostics.
The deliverables include all-atom poses, heavy and full atom maps and an auditable
network. Optional engine environments prepare and smoke-test runnable jobs.
Production simulations and free-energy estimation belong to the downstream engine.

## Current Status

- Version 0.2.1. See [the CLI guide](README.md) for CPU RDKit, optional nvMolKit,
  intermediate selection, schema 2, engine preparation and output conventions.
- [Reliability fixes](docs/plans/2026-12-19-preflight-reliability.md) include
  isolated GPU batches with CPU recovery, receptor sequence and backbone checks,
  pair-specific provisional stereo rejection, representative MD on retained jobs,
  and locked publication with recovery of missing shared charges.
- [All-atom RBFE preparation](docs/plans/2026-12-19-all-atom-rbfe.md) is implemented.
  Both review rounds (14 and 12 issues) have fixes or documentation.
- [OpenFF development series](benchmarks/README.md) on macOS arm64 with Python
  3.12.15 and RDKit 2026.09.3. Of 76 held-out poses, 73 had RMSD below 2 Å.
  With 84 pairs as in 0.1, component counts fell from 1/4/8 to 1/1/3 for TYK2,
  p38 and HIF2α. Defaults spend 88 pairs, with 11 independent cycles.
  Three separate CPU MCS runs of 1,150 pairs each matched the baseline options
  on all 3,324 attempts where the unseeded search finished.
- [OpenFE](docs/openfe.md) and [cuFEP](docs/cufep.md) passed real CPU tests on
  synthetic systems. Both screened 88 pairs. Including replacements, OpenFE
  and cuFEP prepared 88 and 83 pairs, respectively. Their networks have 1/2/3
  and 1/2/16 components. Inspect each report for lost ring stereo, charge
  failures and native mapping rejections. AM1-BCC sometimes fails for HIF2α lig_336.
- 178 CPU tests passed in each RDKit stereo mode. The engine environment passed
  181 including both native tests and PDBFixer. The GPU device test passed on Linux.
  See the [portable format](docs/format.md).
- HIF2α remains split. Virtual molecules need protonation and pose review. No
  independent validation or ΔΔG measurements.
- [GPU checks](benchmarks/README.md#gpu-実機検証) on an idle RTX PRO 6000
  Blackwell with nvMolKit 0.8.0 passed the small control but timed out on all
  nine OpenFF batches. The HIF2α CLI run reported a CUDA illegal memory access.
  CPU recovery preserved all 88 pairs. Use CPU on this setup. The cause remains open.

## Change Log

### 2026-12-19 — [progress] Test the GPU worker on Blackwell

- The review pair timed out even with an idle device. Direct nvMolKit calls
  reproduced the stall. CPU recovery matched the CPU candidates on all
  1,150 OpenFF pairs in each of three trials. No GPU candidates returned for
  those batches. See `benchmarks/measurements/v021-gpu.jsonl` and
  `benchmarks/README.md` for conditions, coverage and timings.

### 2026-12-19 — [progress] Check fallback on the Linux host with CUDA masked

- At 63a60c0, Python 3.12.3 and RDKit 2026.9.2 passed 178 CPU tests. Simulated
  worker failures matched the CPU candidates for the reported pair and 1,150
  OpenFF pairs. With one worker, seed 42 and a one-second batch deadline, all
  88 selected pairs matched the same-host CPU SDFs and maps. Six edges differed
  from the earlier macOS plan. See local `results/v021-gpu-ssh/README.md`.
  Hardware checks were deferred because every GPU had active compute jobs.

### 2026-12-19 — [progress] Verify the second review fixes

- Closed the [0.2.1 plan](docs/plans/2026-12-19-preflight-reliability.md).
  Both budgets preserved the original pair files. Checked 342 systems and
  40 CPU smoke trajectories. An additional lig_336 charge check failed four
  times out of five. See `benchmarks/measurements/v021-preflight.jsonl` and
  `benchmarks/measurements/v021-mcs.jsonl`. GPU faults were simulated.

### 2026-12-19 — [design] Address the second review

- The [0.2.1 plan](docs/plans/2026-12-19-preflight-reliability.md) covers GPU
  recovery, chain breaks, provisional stereo, representative MD and publication.

### 2026-12-19 — [progress] Audit the full engine runs

- Both engines checked all selected edges. Prepared 342 complex or solvent systems
  with finite energies at 684 endpoints and ran 40 short MD trajectories. See
  `benchmarks/measurements/v02-engines.jsonl` and `benchmarks/README.md`.
- Distinguished lost stereochemistry from other conversion errors. Device
  validation for the revised NVIDIA code and production runs remain pending.

### 2026-12-19 — [progress] Prepare all-atom networks and native engines

- Fixed stereo, symmetry, pose and file handling issues from PR 1. Added schema 2,
  fixed-budget intermediates and engine validation. See `benchmarks/README.md`.
- OpenFE 1.13.0 and cuFEP built both legs and ran short CPU dynamics locally.
  Full-series checks continue. The updated GPU path awaits device validation.

### 2026-12-19 — [design] Plan all-atom preparation and engine checks

- See [the approved plan](docs/plans/2026-12-19-all-atom-rbfe.md) for the PR review,
  fixed-budget intermediate selection and OpenFE/cuFEP validation.

### 2026-12-19 — [progress] Check pull requests and main on GitHub Actions

- Added `.github/workflows/ci.yml` to run the progress guard, Ruff and CPU tests
  on Ubuntu with Python 3.12. Real-device GPU validation remains separate.

### 2026-12-19 — [design] Share instructions and checks across agents

- Codex and Claude Code share `CLAUDE.md` to keep scientific constraints and
  validation steps consistent. Added a progress check and `docs/plans/README.md`.

### 2026-12-19 — [progress] Implement the initial preparation workflow

- Added series-seeded search, selective retries, protein-frame pose transfer,
  budgeted edge selection and per-pair output. Recorded CPU results in `benchmarks/README.md`.
