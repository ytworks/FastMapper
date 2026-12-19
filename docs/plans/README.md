# Implementation plans

For a substantial change to methods, interfaces or multiple modules, record the
design before implementation in `docs/plans/YYYY-MM-DD-<topic>.md`. Use English
or Japanese. Keep simple fixes in the issue or change description.

```markdown
# Topic

Status: Planned
Refs: related issue, previous plan, method or benchmark

## Context
What user problem does this solve? What reproduces it?

## Approach
What changes, what stays compatible, and why?

## Invariants
Which chemical, coordinate, budget or output contracts could be affected?

## Verification
Which CPU tests, GPU checks or benchmarks demonstrate the change?
Which comparisons, tolerances and failure cases matter?
```

Use one status line with `Planned`, `In progress`, `Done` or `Dropped`. Add evidence
and remaining uncertainties when finishing. Update the [snapshot](../../PROGRESS.md)
at a transition and move lasting user guidance into the appropriate documentation.
