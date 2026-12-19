"""Common receptor export and the optional native PDBFixer audit."""

import json
from types import SimpleNamespace

import pytest

from fastmapper.output import _protein, check_destination
from fastmapper.receptor import _check_backbone, check_receptor


def _residue(number, x, *, chain="A", omit=()):
    return "".join(
        f"ATOM  {3 * number + i:5} {name:4} ALA {chain}{number:4}    "
        f"{x + dx:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00          {name[1]:>2}\n"
        for i, (name, dx) in enumerate([(" N  ", 0), (" CA ", 1.4), (" C  ", 2.5)])
        if name.strip() not in omit
    )


def test_export_keeps_sequence_and_first_model_with_non_utf8_headers(tmp_path):
    source, common = tmp_path / "input.pdb", tmp_path / "protein.pdb"
    seq = "SEQRES   1 A    2  ALA ALA"
    atoms = _residue(1, 0) + _residue(2, 3.83)
    source.write_bytes(
        b"\xef\xbb\xbfREMARK \xff legacy text\r\n"
        + (seq.ljust(72) + "1ABC0001\nMODEL        1\n" + atoms + "TER\nENDMDL\n").encode()
        + b"MODEL        2\n"
        + _residue(1, 9).encode()
    )
    _protein(source, common, ())
    assert common.read_text() == seq + "\n" + atoms + "TER\nEND\n"


def test_export_does_not_join_segments_across_removed_chains(tmp_path):
    source, common = tmp_path / "input.pdb", tmp_path / "protein.pdb"
    water = "HETATM   41  O   HOH B  10       1.000   2.000   3.000  1.00  0.00           O\n"
    source.write_text(water + "TER\n" + _residue(1, 0) + water + _residue(1, 8))
    _protein(source, common, ())
    assert common.read_text() == _residue(1, 0) + "TER\n" + _residue(1, 8) + "END\n"


def test_invalid_coordinates_on_explicit_receptor_hydrogen(tmp_path):
    source = tmp_path / "input.pdb"
    source.write_text(
        _residue(1, 0)
        + "ATOM      4  H   ALA A   1         nan   0.000   0.000  1.00  0.00           H\n"
    )
    with pytest.raises(ValueError, match="Invalid PDB atom at line 4"):
        _protein(source, tmp_path / "protein.pdb", ())


def test_reject_mount_before_publishing(tmp_path, monkeypatch):
    monkeypatch.setattr(type(tmp_path), "is_mount", lambda path: path == tmp_path)
    with pytest.raises(ValueError, match="mount point.*subdirectory"):
        check_destination(tmp_path)
    check_destination(tmp_path / "new")


@pytest.mark.parametrize("missing,limit", [(False, 1.6), (True, 4.2)])
def test_only_backbone_separation_triggers_break(missing, limit):
    def residue(i, name):
        atom = SimpleNamespace(index=i, name=name)
        return SimpleNamespace(name="ALA", id=str(i + 1), insertionCode=" ", atoms=lambda: [atom])

    pair = [residue(0, "CA" if missing else "C"), residue(1, "CA" if missing else "N")]
    chain = SimpleNamespace(id="A", residues=lambda: pair)
    _check_backbone(chain, [(0, 0, 0), (limit, 0, 0)])
    with pytest.raises(ValueError, match="chain break.*ALA1 and ALA2"):
        _check_backbone(chain, [(0, 0, 0), (limit + 0.1, 0, 0)])


def test_native_sequence_and_geometry_audit(tmp_path):
    pytest.importorskip("pdbfixer")
    source, common = tmp_path / "input.pdb", tmp_path / "protein.pdb"

    def audit(text):
        source.write_text(text)
        _protein(source, common, ())
        result = check_receptor(common)
        json.dumps(result, allow_nan=False)
        return result

    # A numbering gap alone is inconclusive. Here SEQRES is the only
    # evidence of a missing glycine, as the C and N are 1.33 Å apart.
    pair = _residue(1, 0) + _residue(3, 3.83)
    assert "SEQRES" in audit(pair)["warnings"][0]
    with pytest.raises(ValueError, match="Missing internal.*GLY"):
        audit("SEQRES   1 A    3  ALA GLY ALA\n" + pair)

    adjacent = _residue(1, 0) + _residue(2, 3.83)
    report = audit("SEQRES   1 A    4  SER ALA ALA TYR\n" + adjacent)
    assert report["unmodeled_terminal_residues"] == 2
    assert report["seqres_checked"] == 1 and not report["warnings"]
    assert audit("SEQRES   1 A    2  GLY GLY\n" + adjacent)["warnings"]

    with pytest.raises(ValueError, match="chain break.*C–N"):
        audit(_residue(1, 0) + _residue(2, 8))
    with pytest.raises(ValueError, match="chain break.*CA–CA"):
        audit(_residue(1, 0, omit={"C"}) + _residue(2, 8))
    assert audit(_residue(1, 0) + "TER\n" + _residue(1, 8))["chains"] == 2
    assert audit(_residue(1, 0) + _residue(2, 8, chain="B"))["chains"] == 2
