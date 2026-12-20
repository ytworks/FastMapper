# Progress log

Maintain [PROGRESS.md](../../PROGRESS.md) in English as shared context for the next
session. Update it with a significant method, default or interface change, plan
transition, new validation result, or blocker and its resolution. Routine editing,
formatting and behavior-preserving refactors need no entry.

Keep the file within 200 lines, with these three second-level headings in order.

| Heading | Content | Limit |
|---|---|---|
| `Product` | Intended scope, inputs and outputs | 25 lines |
| `Current Status` | Replace with the current implementation, evidence and open items | 80 lines |
| `Change Log` | Newest first, one third-level heading per entry | 10 entries, 10 lines each |

Use `### YYYY-MM-DD — [design|progress|amendment] headline`, picking one category.
Count the entry heading and any trailing blank lines in its limit. Summarize what
changed, why a decision was made, and where the evidence or plan is. Use repository
paths in entries so they still make sense when moved to the archive.
Give measurement conditions or link the exact report. State skipped or pending checks.

Preserve historical entries verbatim. Correct an old entry with a new amendment.
When the budget is exceeded, follow [the archiving procedure](../../docs/progress/archiving.md).
Keep the snapshot, relevant plans and user documentation in sync.

Run `python3 scripts/check_progress_size.py` for the strict check. Claude Code's
SessionStart hook runs the same read-only check in warning mode. The default
pytest suite checks the repository log in strict mode.
