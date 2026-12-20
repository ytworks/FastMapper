"""Check the project log from a test run or the Claude Code SessionStart hook."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "PROGRESS.md"
SECTIONS = ("Product", "Current Status", "Change Log")
LIMITS = {"Product": 25, "Current Status": 80}


def problems_in(text: str) -> list[str]:
    lines = text.splitlines()
    issues = []
    headings = []
    entries = []
    section = None
    fence = None
    for number, line in enumerate(lines, 1):
        # Count fenced lines toward the budget but ignore headings inside examples.
        if fence:
            marker = line.strip()
            if marker.startswith(fence) and not marker.strip(fence[0]):
                fence = None
            continue
        opening = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if opening:
            fence = opening.group(1)
        elif line.startswith("## "):
            section = line[3:].strip()
            headings.append((number, section))
        elif section == "Change Log" and line.startswith("### "):
            entries.append(number)

    if tuple(name for _, name in headings) != SECTIONS:
        issues.append("expected the sections Product, Current Status and Change Log in order")
    if len(lines) > 200:
        issues.append(f"{len(lines)} lines (limit 200)")
    for i, (start, name) in enumerate(headings):
        end = headings[i + 1][0] if i + 1 < len(headings) else len(lines) + 1
        size = end - start - 1
        if name in LIMITS and size > LIMITS[name]:
            issues.append(f"{name} has {size} lines (limit {LIMITS[name]})")
    if len(entries) > 10:
        issues.append(f"{len(entries)} entries (limit 10)")
    for start, end in zip(entries, entries[1:] + [len(lines) + 1]):
        if end - start > 10:
            issues.append(f"entry at line {start} has {end - start} lines (limit 10)")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warn", action="store_true", help="display issues without failing")
    args = parser.parse_args()
    try:
        issues = problems_in(LOG.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        issues = [str(exc)]
    if issues:
        print(
            "PROGRESS.md needs attention. " + ". ".join(issues) + ". See docs/progress/archiving.md"
        )
        return 0 if args.warn else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
