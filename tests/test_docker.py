"""Hold the image locks to their sources, and check a built image at its boundary."""

import csv
import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest
from packaging.requirements import Requirement
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper import __version__
from fastmapper.engines import openfe
from fastmapper.fep import load_bundle

ROOT = Path(__file__).resolve().parents[1]
DOCKER = ROOT / "docker"
IMAGE = os.environ.get("FASTMAPPER_TEST_DOCKER")
container = pytest.mark.skipif(
    not IMAGE, reason="Set FASTMAPPER_TEST_DOCKER to a built image such as fastmapper:cpu"
)
_WHEEL_NAMES = (
    "import glob, zipfile; "
    "print(*zipfile.ZipFile(glob.glob('/dist/*.whl')[0]).namelist(), sep='\\n')"
)


def _lines(path):
    text = path.read_text(encoding="utf-8")
    return [line for line in text.splitlines() if line.strip() and not line.startswith("#")]


def test_cpu_lock_pins_every_requirement():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pins = dict(
        re.findall(
            r"^([a-z0-9_.-]+)==(\S+)",
            "\n".join(_lines(DOCKER / "requirements-cpu.lock")),
            re.MULTILINE,
        )
    )
    for requirement in map(Requirement, project["dependencies"]):
        assert requirement.specifier.contains(pins[requirement.name]), requirement


def _check_openfe_lock(lock_lines, environment_lines):
    first, *packages = lock_lines
    assert first == "@EXPLICIT"
    lock = {}
    for line in packages:
        # Each package has a checksum, so the build resolves and trusts nothing.
        url, checksum = line.split("#")
        assert url.startswith("https://conda.anaconda.org/conda-forge/")
        assert re.fullmatch(r"[0-9a-f]{32}", checksum)
        name, version, _ = url.rsplit("/", 1)[1].rsplit("-", 2)
        assert lock.setdefault(name, version) == version
    wanted = dict(
        re.fullmatch(r"  - ([a-z0-9-]+)=?(.*)", line).groups()
        for line in environment_lines
        if line.startswith("  - ") and line != "  - conda-forge"
    )
    # A requirement named without a version must be in the lock as well.
    assert wanted.keys() <= lock.keys(), sorted(wanted.keys() - lock.keys())
    assert wanted["openfe"] == lock["openfe"] == openfe._VERSION
    for name, spec in wanted.items():
        spec = spec.removesuffix(".*")
        assert not spec or lock[name] == spec or lock[name].startswith(spec + "."), name


def test_openfe_lock_holds_the_environment_file():
    _check_openfe_lock(
        _lines(DOCKER / "conda-linux-64-openfe.lock"), _lines(DOCKER / "environment-openfe.yml")
    )


@pytest.mark.parametrize(
    "missing", ["@EXPLICIT", "pip", "pytest", "numpy", "scipy", "networkx", "openfe"]
)
def test_openfe_lock_check_sees_a_missing_line(missing):
    # CI does not build the openfe target, so this check is what notices a lost package,
    # also one the environment file names without a version.
    lines = _lines(DOCKER / "conda-linux-64-openfe.lock")
    package = re.compile(rf"/{re.escape(missing)}-[^-/]+-[^-/]+\.(conda|tar\.bz2)#")
    kept = [line for line in lines if line != missing and not package.search(line)]
    assert len(kept) == len(lines) - 1
    with pytest.raises(AssertionError):
        _check_openfe_lock(kept, _lines(DOCKER / "environment-openfe.yml"))


def test_default_target_and_build_context():
    dockerfile = (DOCKER / "Dockerfile").read_text()
    stages = re.findall(r"^FROM \S+ AS (\S+)", dockerfile, re.MULTILINE)
    # A build without --target must not need the cuFEP image, which only exists locally.
    assert stages[-1] == "cpu" and set(stages) == {"wheel", "openfe", "cufep", "cpu"}
    for name in ("README.md", "README.ja.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert all(f"--target {stage}" in text for stage in ("openfe", "cufep")), name
    # Allow list of what the build copies. Inputs next to the sources stay out of it.
    rules = _lines(ROOT / ".dockerignore")
    assert rules[0] == "*" and all(rule.startswith("!") for rule in rules[1:])
    assert {rule[1:] for rule in rules[1:]} == {
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "src/fastmapper/**/*.py",
        "docker/requirements-cpu.lock",
        "docker/conda-linux-64-openfe.lock",
    }


def test_documented_cufep_base_is_the_default_of_the_build():
    # The guides build the cuFEP image of one revision and name it. The build uses the
    # same name when none is given, so an unchecked cufep:latest is never taken silently.
    dockerfile = (DOCKER / "Dockerfile").read_text()
    (base,) = re.findall(r"^ARG CUFEP_IMAGE=(\S+)$", dockerfile, re.MULTILINE)
    for name in ("README.md", "README.ja.md", "docs/cufep.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        (revision,) = set(re.findall(r"git -C cuFEP checkout ([0-9a-f]{40})", text))
        assert base == f"cufep:{revision[:7]}" and revision in dockerfile, name
        assert f"docker build -f cuFEP/docker/Dockerfile -t {base} cuFEP" in text, name
        assert f"--build-arg CUFEP_IMAGE={base}" in text, name


def _inputs(folder):
    mol = Chem.AddHs(Chem.MolFromSmiles("O=C(N)c1ccccc1"))
    assert AllChem.EmbedMolecule(mol, randomSeed=12) == 0
    conf = mol.GetConformer()
    conf.SetPositions(conf.GetPositions() + [11, 23, -8])
    with Chem.SDWriter(str(folder / "ref.sdf")) as w:
        w.write(mol)
    (folder / "input.csv").write_text(
        "ID,SMILES\nA,NC(=O)c1ccc(F)cc1\nR,NC(=O)c1ccccc1\n"
        "B,NC(=O)c1ccc(Cl)cc1\nC,NC(=O)c1ccc(C)cc1\n",
        encoding="utf-8",
    )
    (folder / "pocket.pdb").write_text(
        "ATOM      1  CA  ALA A   1      11.000  23.000  -2.000  1.00  0.00           C  \nEND\n"
    )
    # Paths as the container sees them, below the mounted working folder.
    return ["--csv", "input.csv", "--reference", "ref.sdf", "--pdb", "pocket.pdb"] + [
        "--conformers",
        "2",
        "--workers",
        "2",
    ]


def _run(folder, *command):
    # No network, and the calling user, who has no account in the image.
    return subprocess.run(
        ["docker", "run", "--rm", "--init", "--network", "none"]
        + ["-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{folder}:/work", IMAGE, *command],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def _tree(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@container
def test_wheel_holds_only_the_modules(tmp_path):
    # Every image installs this wheel. Local inputs next to the sources must not be in it.
    for name in ("pyproject.toml", "README.md", "LICENSE", ".dockerignore"):
        shutil.copy(ROOT / name, tmp_path / name)
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(DOCKER, tmp_path / "docker")
    for stray in ("local_sample.sdf", "local_sample.sqlite", "engines/private.csv"):
        (tmp_path / "src/fastmapper" / stray).write_text("private")
    tag = f"fastmapper-test-wheel:{os.getpid()}"
    build = subprocess.run(
        ["docker", "build", "-q", "-f", str(tmp_path / "docker/Dockerfile")]
        + ["--target", "wheel", "-t", tag, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert build.returncode == 0, build.stderr
    try:
        listing = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", tag, "python", "-c", _WHEEL_NAMES],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
    finally:
        subprocess.run(["docker", "rmi", "-f", tag], capture_output=True, check=False)
    modules = {str(p.relative_to(ROOT / "src")) for p in (ROOT / "src").rglob("*.py")}
    assert {n for n in listing.stdout.split() if ".dist-info/" not in n} == modules


@container
def test_image_plans_for_the_calling_user(tmp_path):
    version = _run(tmp_path, "fastmapper", "--version")
    assert (version.returncode, version.stdout.strip()) == (0, __version__), version.stderr
    done = _run(tmp_path, "fastmapper", *_inputs(tmp_path), "--out", "results/run01")
    assert done.returncode == 0, done.stderr
    out = tmp_path / "results/run01"
    # Published as a whole, with no staging folder left, and owned by the caller.
    assert [p.name for p in out.parent.iterdir()] == ["run01"]
    assert {(p.stat().st_uid, p.stat().st_gid) for p in [out, *out.rglob("*")]} == {
        (os.getuid(), os.getgid())
    }
    report = json.loads((out / "report.json").read_text())
    assert report["version"] == __version__ and report["reference"] == "R"
    assert report["connected"] and not report["isolates"]
    # Read the files back on the host: the reference keeps every atom where it was.
    poses = {
        m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(out / "poses.sdf"), removeHs=False)
    }
    assert set(poses) == set("ARBC")
    (ref,) = Chem.SDMolSupplier(str(tmp_path / "ref.sdf"), removeHs=False)
    assert [a.GetAtomicNum() for a in ref.GetAtoms()] == [
        a.GetAtomicNum() for a in poses["R"].GetAtoms()
    ]
    assert np.array_equal(
        ref.GetConformer().GetPositions(), poses["R"].GetConformer().GetPositions()
    )
    manifest, mols = load_bundle(out)
    assert {entry["id"] for entry in manifest["ligands"].values()} == set(poses)
    assert {m.GetProp("FastMapper_ID") for m in mols.values()} == set(poses)
    with (out / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        a, b = Chem.SDMolSupplier(str(out / row["sdf"]), removeHs=False)
        info = json.loads((out / row["json"]).read_text())
        for key, mol in (("id_a", a), ("id_b", b)):
            assert row[key] == mol.GetProp("_Name") == info[key]
            assert np.array_equal(
                mol.GetConformer().GetPositions(), poses[row[key]].GetConformer().GetPositions()
            )
        assert all(
            a.GetAtomWithIdx(i).GetAtomicNum() == b.GetAtomWithIdx(j).GetAtomicNum()
            for i, j in info["atom_pairs"]
        )


@container
def test_image_keeps_exit_codes_and_existing_files(tmp_path):
    args = _inputs(tmp_path)
    (tmp_path / "results/kept").mkdir(parents=True)
    (tmp_path / "results/kept/note.txt").write_text("mine")
    before = _tree(tmp_path)
    # The mounted working folder itself and a folder with content are both refused.
    for destination in (".", "/work", "results/kept"):
        refused = _run(tmp_path, "fastmapper", *args, "--out", destination)
        assert refused.returncode == 2, (destination, refused.stderr)
        assert _tree(tmp_path) == before
    assert {p.name for p in (tmp_path / "results").iterdir()} == {"kept"}
    # A ligand of another net charge stays an isolate of a written, partial network.
    with (tmp_path / "input.csv").open("a") as f:
        f.write("ion,[NH3+]Cc1ccccc1\n")
    partial = _run(tmp_path, "fastmapper", *args, "--out", "results/partial")
    assert partial.returncode == 3, partial.stderr
    report = json.loads((tmp_path / "results/partial/report.json").read_text())
    assert report["isolates"] == ["ion"] and not report["connected"]
