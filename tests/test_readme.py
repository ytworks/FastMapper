"""Keep both READMEs in step with the command-line options and with each other."""

import re
from pathlib import Path

import pytest

from fastmapper import fep
from fastmapper.cli import parser

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("README.md", "README.ja.md")
FENCE = re.compile(r"^```.*?^```$", re.MULTILINE | re.DOTALL)


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", NAMES)
def test_readme_lists_every_option(name, capsys):
    options = {s for a in parser()._actions for s in a.option_strings if s.startswith("--")}
    with pytest.raises(SystemExit):
        fep.main(["prepare", "--help"])
    options |= set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", capsys.readouterr().out))
    text = _read(name)
    missing = [
        option
        for option in sorted(options - {"--help"})
        if not re.search(rf"(?<![\w-]){option}(?![\w-])", text)
    ]
    assert not missing


def test_readmes_share_code_blocks_and_heading_levels():
    english, japanese = map(_read, NAMES)
    blocks = FENCE.findall(english)
    assert blocks and blocks == FENCE.findall(japanese)
    levels = [
        [len(marks) for marks in re.findall(r"^(#+) ", FENCE.sub("", text), re.MULTILINE)]
        for text in (english, japanese)
    ]
    assert levels[0] == levels[1]
