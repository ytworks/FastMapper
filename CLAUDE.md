# FastMapper

FastMapper prepares ligand transformations for relative binding free energy (RBFE)
calculations. It takes an ID/SMILES CSV, one bound reference SDF and a receptor PDB in
the same frame. It produces all-atom poses, an edge list and atom maps. Optional
adapters prepare and test both legs before downstream production simulations.

## Session start

Read [PROGRESS.md](PROGRESS.md) first, then the applicable plan under
[docs/plans/](docs/plans/README.md). Check the working tree for existing edits and
read the affected code and tests. Share these instructions between Codex and Claude Code.

## Execution

@.claude/rules/execution.md

## Progress log

@.claude/rules/progress-log.md

## RBFE preparation

@.claude/rules/rbfe-invariants.md

## Where to work

| Change | Under `src/fastmapper/` | First tests to run |
|---|---|---|
| CSV, SDF identity, CLI, output formats | `atoms.py`, `inputs.py`, `cli.py`, `output.py` | `tests/test_atoms.py`, `tests/test_cli.py` |
| Common cores, symmetry, stereochemistry, retries | `mcs.py` | `tests/test_mcs.py` |
| nvMolKit batching and CPU validation | `gpu.py`, `_gpu_worker.py`, `mcs.py` | `tests/test_gpu.py`, `tests/test_mcs.py` |
| Sequence, PDB parsing and chain continuity | `receptor.py`, `output.py` | `tests/test_receptor.py` |
| Pocket contacts and restrained poses | `pose.py`, `planner.py` | `tests/test_pose.py`, `tests/test_cli.py` |
| Candidates, eligibility, budget and cycles | `network.py`, `planner.py` | `tests/test_network.py`, `tests/test_cli.py` |
| Virtual intermediates and edge replacement | `intermediates.py`, `planner.py` | `tests/test_intermediates.py` |
| Portable bundle and fallback edges | `fep.py`, `publication.py`, `output.py` | `tests/test_fep.py`, `tests/test_preflight.py` |
| Engine setup, smoke tests and launchers | `engines/` | `tests/test_openfe_adapter.py`, `tests/test_cufep_adapter.py` |

The official images are built from `docker/`. Their locks and the behavior of a built
image are checked in `tests/test_docker.py`.

Keep the CLI, Python settings, both READMEs and observable results consistent.
Update [README.md](README.md) and its Japanese version [README.ja.md](README.ja.md) together.
Document intentional differences, including the CLI and library worker defaults.
Use [docs/gpu.md](docs/gpu.md) for NVIDIA setup and
[benchmarks/README.md](benchmarks/README.md) for data provenance and measurements.

## Test policy

- Reproduce a reported bug with a small, shareable example. Check that the regression
  test fails before the fix and passes after it. Exercise all affected entry points.
- Test behavior at the boundary. Read the SDF and JSON back together, check atom
  identities and coordinates, and check output directory state on failures.
- Use fixed seeds and justified tolerances. Simulate timeouts and GPU failures in unit
  tests. Wall time, speedup and availability of external data must not decide CPU tests.
- Keep tests focused. When removing behavior, remove fixtures and checks unique to it.
- For changes affecting scientific results, review an adversarial case such as a reversed
  pair, a symmetric ring, an opposite stereoisomer or a disconnected network. Record
  what was verified, what changed and what remains unverified.
