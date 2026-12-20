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

- [Third review and reproducer](docs/plans/2026-12-20-review-inputs-mcs.md).
  Each native FMCS call owns its molecules. Reference matching, stereo diagnostics,
  zero-occupancy receptor export and GPU worker startup have regression tests.
- Version 0.2.2. See [the CLI guide](README.md) for CPU RDKit, optional nvMolKit,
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
  on all 3,322 attempts where the unseeded search finished in 0.2.2.
- [OpenFE](docs/openfe.md) and [cuFEP](docs/cufep.md) passed real CPU tests on
  synthetic systems. Both screened 88 pairs. Including replacements, OpenFE
  and cuFEP prepared 88 and 85 pairs, respectively. Their networks have 1/2/3
  and 1/2/15 components. Inspect each report for lost ring stereo, charge
  failures and native mapping rejections. AM1-BCC sometimes fails for HIF2α lig_336.
  Recheck p38 partial charges and use legacy RDKit perception with OpenFF 0.19.1.
- 197 CPU tests passed in each RDKit stereo mode on macOS and Linux. The engine
  environment passed 200 including both native tests and PDBFixer. The GPU
  device test passed on Linux with CPU recovery on the known problem pair.
  See the [portable format](docs/format.md).
- [Official images](docs/plans/2026-12-20-docker-images.md) for CPU planning, OpenFE
  and cuFEP build from `docker/Dockerfile` with locked packages. No image is
  published and the GPU search is left out. See the [checks](benchmarks/README.md).
- HIF2α remains split. Virtual molecules need protonation and pose review. No
  independent validation or ΔΔG measurements.
- [GPU checks](benchmarks/README.md#gpu-実機検証) on an idle RTX PRO 6000
  Blackwell with nvMolKit 0.8.0 passed the small control but timed out on all
  nine OpenFF batches. The HIF2α CLI run reported a CUDA illegal memory access.
  CPU recovery preserved all 88 pairs. Use CPU on this setup. The cause remains open.

## Change Log

### 2026-12-20 — [amendment] Address the review of the Docker images

- Amends "Build and check the official Docker images". The wheel in the images
  now holds the modules only. The cuFEP base is fixed to revision 9a7fbe9. The
  earlier cuFEP preparation ran without a GPU, so its backend was stock OpenMM.
  With `--gpus all` the same plan gave cuPotential and the same pairs. `openfe`
  is linux/amd64 only. `fastmapper:cpu` on linux/arm64 was checked in the review
  of PR #3. See `docs/plans/2026-12-20-docker-images.md` and `benchmarks/README.md`.
  Not checked: rootless Docker and `openfe` under emulation.

### 2026-12-20 — [progress] Build and check the official Docker images

- Closed the [image plan](docs/plans/2026-12-20-docker-images.md). `fastmapper:cpu`
  (0.64 GB) gave the host's TYK2 files apart from timings. In `fastmapper:openfe`
  (7.6 GB) and `fastmapper:cufep`, on cuFEP 9a7fbe9 with OpenMM 8.6.1, the native
  tests passed and TYK2 preparation gave the counts of the 0.2.2 record. Both
  engine builds now stop when the environment lacks what `fastmapper-fep` needs.
  See `benchmarks/README.md` and `benchmarks/measurements/v022-docker.jsonl`.
  Not checked: p38 and HIF2α in the images, production runs and linux/arm64.

### 2026-12-20 — [design] Plan the official Docker images

- The [image plan](docs/plans/2026-12-20-docker-images.md) puts three targets in
  `docker/Dockerfile`: `cpu`, `openfe` and `cufep`, the last on top of a locally
  built cuFEP image. Packages come from locks with checksums. No image is
  published and the nvMolKit search is left out, because no GPU candidate was
  adopted on the Blackwell device. The images have no entry point, so that the
  documented commands and their exit codes are the same in a container.

### 2026-12-20 — [progress] Verify 0.2.2 with both engines

- Checked 346 systems, 692 endpoints and 40 short CPU MD trajectories. Relative
  to 0.2.1, ligand charges varied by up to 0.0591 e in p38. HIF2α lig_336
  changed the retained edges in both engines. See `benchmarks/README.md` and
  `benchmarks/measurements/v022-*.jsonl` for conditions and remaining limits.
  Production simulations and independent validation remain outside these tests.

### 2026-12-20 — [progress] Isolate FMCS calls and address the third review

- Implemented the [0.2.2 plan](docs/plans/2026-12-20-review-inputs-mcs.md).
  The stress workload completed 80/80 processes on each host. Both ligand
  budgets preserved the previous pair SDFs and maps. On the Blackwell device
  the controls succeeded and the difficult pair used CPU after a 10 s timeout.
  Full-series engine rechecks and repeated MCS comparisons are in progress.

### 2026-12-20 — [design] Investigate the third review

- Reproduced intermittent parallel FMCS crashes on macOS at c2f0ba6. Four
  crash reports included RingInfo::initFusedRings. In three additional rounds
  with four workers, the original failed in 1/48 processes and per-call copies
  in 0/48. See `docs/plans/2026-12-20-review-inputs-mcs.md` for the workload,
  input and GPU findings. No implementation change or Linux retest yet.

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
