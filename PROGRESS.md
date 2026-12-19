# FastMapper progress

See the [log rules](.claude/rules/progress-log.md) and [archive](docs/progress/archive/change-log.md).

## Product

FastMapper prepares sparse RBFE networks from an ID/SMILES CSV, one bound reference
SDF and a receptor PDB. It aims to reduce the number of transformations while keeping
chemical correspondence, pocket fit and enough redundant paths for diagnostics.
The deliverables are poses, pair SDFs, heavy-atom maps and an auditable network.
Force-field setup, simulation and free-energy estimation belong to the downstream engine.

## Current Status

- Version 0.1.0. The Python CLI supports CPU RDKit and optional NVIDIA nvMolKit
  candidate searches. Read the [README](README.md) for inputs, budgets and output formats.
- CPU checks on macOS arm64 with Python 3.12.15 and RDKit 2026.09.3 passed.
  GPU interface and fallback tests use mocks. The [real-device test](docs/gpu.md)
  and GPU performance remain unverified.
- [OpenFF development benchmark](benchmarks/README.md) covered 79 ligands and
  1,150 possible pairs. With 4 workers and default settings, 73 of 76 held-out
  poses were within 2 Å. The 84 selected edges formed 1 component for TYK2,
  4 for p38 and 8 for HIF2α. The latter two networks remain disconnected.
- Open questions include recovery of difficult connections without weakening
  chemistry and validation on independent series. No measured ΔΔG accuracy yet.
  Automatic intermediate generation is outside the current implementation.

## Change Log

### 2026-12-19 — [progress] Check pull requests and main on GitHub Actions

- Added `.github/workflows/ci.yml` to run the progress guard, Ruff and CPU tests
  on Ubuntu with Python 3.12. Real-device GPU validation remains separate.

### 2026-12-19 — [design] Share instructions and checks across agents

- Codex and Claude Code share `CLAUDE.md` to keep scientific constraints and
  validation steps consistent. Added a progress check and `docs/plans/README.md`.

### 2026-12-19 — [progress] Implement the initial preparation workflow

- Added series-seeded search, selective retries, protein-frame pose transfer,
  budgeted edge selection and per-pair output. Recorded CPU results in `benchmarks/README.md`.
