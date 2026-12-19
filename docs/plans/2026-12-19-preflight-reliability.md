# FastMapper 0.2.1 review follow-up

Status: In progress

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

Reproduce the review cases offline. Run both RDKit stereo modes, mocked GPU
faults, native CPU checks and the OpenFF series. Compare to 03d452f. Defer
physical GPU tests until a device is available. No SSH or production runs.
