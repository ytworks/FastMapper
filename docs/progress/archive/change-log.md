# FastMapper change log archive

Recent entries remain in [PROGRESS.md](../../../PROGRESS.md).

<!-- ARCHIVE-INSERT-POINT -->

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
