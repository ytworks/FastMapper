"""Validate the project log and the Claude Code session warning behavior."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_progress_size.py"


def test_repository_progress_log():
    subprocess.run([sys.executable, "-I", str(SCRIPT)], check=True)


@pytest.fixture
def check_log(tmp_path):
    copy = tmp_path / "test project" / "scripts" / SCRIPT.name
    copy.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, copy)

    def run(text, *flags):
        (copy.parents[1] / "PROGRESS.md").write_text(text, encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-I", str(copy), *flags],
            cwd=tmp_path,
            check=False,
            capture_output=True,
            text=True,
        )

    return run


def test_examples_do_not_count_as_headings_or_entries(check_log):
    text = "## Product\n## Current Status\n## Change Log\n~~~md\n## Example\n### Entry\n~~~\n"
    result = check_log(text + "### Real entry\n" * 10)
    assert result.returncode == 0 and not result.stdout


@pytest.mark.parametrize(
    "text",
    [
        "## Product\n## Change Log\n",
        "## Product\n" + "x\n" * 26 + "## Current Status\n## Change Log\n",
        "## Product\n## Current Status\n## Change Log\n" + "### Entry\n" * 11,
        "## Product\n## Current Status\n## Change Log\n### Entry\n" + "x\n" * 10,
    ],
)
def test_invalid_log_warns_in_session_and_fails_in_strict_mode(check_log, text):
    warning = check_log(text, "--warn")
    strict = check_log(text)
    assert warning.returncode == 0 and strict.returncode == 1
    assert "PROGRESS.md" in warning.stdout and warning.stdout == strict.stdout
