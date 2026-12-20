# FastMapper 0.2.1 review follow-up

Status: Done

Refs: [Review on 03d452f](https://github.com/ytworks/FastMapper/pull/1#pullrequestreview-6422724662),
[all-atom design](2026-12-19-all-atom-rbfe.md).

## Context

The second review confirmed the original 14 fixes and identified 12 issues.
GPU calls may hang. Lost sequence records hide internal gaps. A provisional
stereoisomer can invalidate a whole plan, and a pruned path can claim MD
coverage or leave a runnable directory behind.

## Approach

- Isolate GPU calls in a persistent worker with independent startup and batch
  deadlines. Fail on missing hardware. Warn and finish on CPU after a runtime fault.
- Preserve PDB sequence and segment data, tolerate non-UTF-8 annotations and check
  chain continuity before both engines. Warn when sequence comparison is unavailable.
- Keep provisional stereochemistry out of native jobs. Audit representative MD
  on surviving pairs, discard rejected files and preserve only approved launchers.
- Check engine prerequisites, sort charges, honor umask, lock through the OS and
  recover interrupted publishing without overwriting existing data.

## Invariants

Keep schema 2, original budgets, full-atom partitions, exact native heavy maps,
both legs and endpoints. Preserve existing files and cuFEP source.

## Verification

The two CPU stereo modes each passed 178 tests. The native environment passed
181 tests with only the NVIDIA device test skipped. Tests covered a stalled
worker and its helper process, a crash after a completed chunk, a pruned
representative, absent and mismatched sequences, input checksums, permissions
and publication after forced exits. A three-residue CPU sample ran in both
engines without SEQRES. Deleting its central residue stopped both workflows
with and without SEQRES. Both engines recovered missing shared charges.

The [OpenFF rerun](../../benchmarks/README.md) preserved the same poses and
maps under both budgets. All 88 default edges were screened in each engine.
Including substitutions, 342 systems had finite energies at 684 endpoints.
Ten retained representatives passed short CPU dynamics. OpenFE substituted
one different HIF2α edge after an intermittent AM1-BCC failure for lig_336.
All engine checks ran locally. The subsequent [physical GPU checks](../../benchmarks/README.md#gpu-実機検証)
found timeouts and a CUDA illegal memory access on an idle Blackwell GPU.
Recovery preserved the 88 selected pairs and atom maps. No OpenFF GPU
speedup was observed. Production dynamics and ΔΔG validation remain pending.
