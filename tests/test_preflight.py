"""Exercise publication decisions without requiring either native environment."""

import json

import pytest
from rdkit import Chem

from fastmapper.fep import _prepare


def _simulate(folder, pairs, *, reject=(), alternatives=(), smoke=True, error=None):
    """H, I and J denote helpers. Reject after writing staged inputs."""
    names = sorted(set("".join(pairs)), reverse=True)
    mols = {name: Chem.MolFromSmiles("C") for name in names}
    calls = []

    def edge(tag, pair):
        a, b = pair
        return {
            "tag": tag,
            "a": a,
            "b": b,
            "quality": 1,
            "atom_pairs": [[0, 0]],
            "all_atom_pairs": [[0, 0]],
        }

    manifest = {
        "ligands": {
            name: {"intermediate": name in "HIJ", "undefined_stereo": False} for name in names
        },
        "edges": [edge(f"{i:05d}", pair) for i, pair in enumerate(pairs, 1)],
        "alternatives": [edge(None, pair) for pair in alternatives],
        "budget": len(pairs),
        "sha256": {},
    }

    class Adapter:
        def __init__(self, folder, protein, mols, *, platform):
            self.charges = {name: [0.0] for name in mols}

        def prepare(self, tag, a, b, mapping, run_md):
            calls.append((tag, run_md))
            if error:
                raise error
            (folder / tag).mkdir()
            endpoints = [{"lambda": state, "potential_kj_mol": 1.0} for state in (0, 1)]
            if run_md:
                for e in endpoints:
                    e.update(md_steps=10, final_potential_kj_mol=1.0)
            if (tag, run_md) in reject:
                endpoints[-1]["potential_kj_mol"] = float("inf")
            return {
                "legs": {leg: {"endpoints": endpoints} for leg in ("solvent", "complex")},
                "all_atom_pairs": list(mapping.items()),
            }

        def discard(self, tag):
            (folder / tag).rmdir()

        def finalize(self, edges):
            assert edges
            assert {p.name for p in folder.iterdir()} == {tag for tag, _, _ in edges}
            (folder / "run.sh").touch()

    report = _prepare(folder, None, manifest, mols, Adapter, smoke, "cpu")
    return report, calls


def test_retry_smoke_only_when_representative_is_pruned(tmp_path):
    report, calls = _simulate(tmp_path, ["AH", "HB", "BI", "IC", "AB"], reject={("00002", False)})
    assert calls == [
        ("00001", True),
        ("00002", False),
        ("00003", False),
        ("00004", False),
        ("00005", True),
        ("00003", True),
    ]
    assert report["pruned"] == ["00001"]
    assert report["smoke_tested"] == ["intermediate", "original"]
    assert [r["tag"] for r in report["prepared"] if r["smoke"]] == ["00003", "00005"]
    assert report["components"] == [["A", "B", "C", "I"]]
    assert list(json.loads((tmp_path / "charges.json").read_text())["charges"]) == [
        "A",
        "B",
        "C",
        "I",
    ]


def test_rejected_retry_prunes_recursively_then_refills_with_original(tmp_path):
    report, calls = _simulate(
        tmp_path,
        ["AH", "HB", "BI", "IJ", "JC"],
        reject={("00002", False), ("00003", True)},
        alternatives=["AB", "BC"],
    )
    assert calls[-3:] == [("00003", True), ("R00001", True), ("R00002", False)]
    assert [r["tag"] for r in report["failed"]] == ["00002", "00003"]
    assert set(report["pruned"]) == {"00001", "00004", "00005"}
    assert [r["tag"] for r in report["prepared"]] == ["R00001", "R00002"]
    assert report["smoke_tested"] == ["original"]
    assert report["connected"]


def test_failed_retry_moves_on_to_next_intact_path(tmp_path):
    report, calls = _simulate(
        tmp_path,
        ["AH", "HB", "BI", "IC", "CJ", "JD"],
        reject={("00002", False), ("00003", True)},
    )
    assert calls[-2:] == [("00003", True), ("00005", True)]
    assert report["pruned"] == ["00001", "00004"]
    assert [r["tag"] for r in report["prepared"]] == ["00005", "00006"]
    assert report["smoke_tested"] == ["intermediate"]
    assert report["components"] == [["A"], ["B"], ["C", "D", "J"]]


def test_smoke_disabled_never_retries(tmp_path):
    report, calls = _simulate(
        tmp_path, ["AH", "HB", "BI", "IC"], reject={("00002", False)}, smoke=False
    )
    assert len(calls) == 4 and not any(run_md for _, run_md in calls)
    assert report["smoke_tested"] == []


def test_no_survivors_have_no_smoke_or_runnable_files(tmp_path):
    report, _ = _simulate(tmp_path, ["AH", "HB"], reject={("00002", False)})
    assert report["pruned"] == ["00001"]
    assert report["smoke_tested"] == report["prepared"] == []
    assert not report["connected"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("error", [ModuleNotFoundError("openmm"), FileNotFoundError("sqm")])
def test_backend_environment_errors_abort_preparation(tmp_path, error):
    with pytest.raises(type(error), match=str(error)):
        _simulate(tmp_path, ["AB"], error=error)
