# Archiving progress

When [the progress log](../../PROGRESS.md) exceeds its [limits](../../.claude/rules/progress-log.md),
keep the five newest entries in the active log and move older entries, if any,
to the [archive](archive/change-log.md). Insert them immediately after the
`ARCHIVE-INSERT-POINT` comment, preserving their text and newest-first order.

Shorten the product description or status snapshot in place as needed. Move detail
to a plan or benchmark report. Correct a past entry with a new amendment that names
the original entry. Run `python3 scripts/check_progress_size.py` from the project
root and check that each moved entry appears exactly once across both files.
