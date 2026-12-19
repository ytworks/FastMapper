import json
import os
import signal
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from fastmapper import _gpu_worker, gpu
from fastmapper.cli import main, parser
from fastmapper.mcs import Search
from fastmapper.planner import Settings


@pytest.fixture
def fake_device(tmp_path, monkeypatch):
    """Exercise the normal worker entry point in a fresh interpreter without CUDA."""
    (tmp_path / "torch.py").write_text(
        "import os\n"
        "from types import SimpleNamespace\n"
        "cuda = SimpleNamespace(is_available=lambda: os.environ['FAKE_DEVICE'] != 'no_device',\n"
        "                       get_device_capability=lambda: (8, 0))\n"
    )
    package = tmp_path / "nvmolkit"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "mcs.py").write_text(
        """
import json, os, signal, subprocess, sys, time
from types import SimpleNamespace

mode = os.environ["FAKE_DEVICE"]
if mode == "unavailable":
    raise ImportError("missing library")
if mode == "startup_timeout":
    time.sleep(8)
if mode == "helper":
    # The helper inherits captured stdout/stderr and ignores TERM even though
    # the worker itself exits on TERM. Spawn before the startup handshake.
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(12)"])
    signal.signal(signal.SIGTERM, previous)
    with open(os.environ["FAKE_LOG"], "w") as log:
        print(helper.pid, file=log)

calls = 0
def findMCS(mols, *, pairs, **kwargs):
    global calls
    calls += 1
    with open(os.environ["FAKE_LOG"], "a") as log:
        print(json.dumps([os.getpid(), len(mols), pairs]), file=log)
    if mode == "immediate_error":
        raise RuntimeError("GPU execution fault")
    if mode == "helper":
        time.sleep(8)
    if calls == 2:
        if mode == "error":
            raise ValueError("queue overflow")
        if mode == "exit":
            os._exit(17)
        if mode == "hang":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            time.sleep(8)
    return [SimpleNamespace(pair=p, canceled=False, num_atoms=3, num_bonds=2,
            atom_mapping=[[0, 0], [1, 1], [2, 2]], bond_mapping=[[0, 0], [1, 1]])
            for p in pairs]
"""
    )
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_DEVICE", "ok")
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return log


def test_gpu_worker_prefers_parent_checkout(fake_device, monkeypatch):
    # A stale installation, or a package in cwd, can lack the worker entirely.
    other = fake_device.parent / "fastmapper"
    other.mkdir()
    (other / "__init__.py").touch()
    monkeypatch.chdir(fake_device.parent)
    assert gpu.gpu_available()
    assert os.environ["PYTHONPATH"] == str(fake_device.parent)


def test_gpu_worker_rejects_foreign_checkout(fake_device, monkeypatch):
    monkeypatch.setattr(gpu, "_receive", lambda *_: {"ready": True, "package": "other"})
    with pytest.raises(RuntimeError, match="package mismatch"):
        gpu.gpu_search([Chem.MolFromSmiles("C")], [(0, 0)], timeout=1)


def test_gpu_device_absence_is_distinct_from_startup_error(fake_device, monkeypatch):
    monkeypatch.setenv("FAKE_DEVICE", "no_device")
    with pytest.raises(gpu.GpuDeviceUnavailable, match="CUDA device"):
        gpu.gpu_search([Chem.MolFromSmiles("C")], [(0, 0)], timeout=1)
    monkeypatch.setenv("FAKE_DEVICE", "unavailable")
    with pytest.raises(RuntimeError, match="missing library") as error:
        gpu.gpu_search([Chem.MolFromSmiles("C")], [(0, 0)], timeout=1)
    assert not isinstance(error.value, gpu.GpuDeviceUnavailable)


def test_gpu_session_reuses_worker_and_appends_molecules(fake_device):
    mols = [Chem.MolFromSmiles(s) for s in ["CCCO", "CCCN"]]
    with ThreadPoolExecutor(2) as pool, closing(Search(mols, 1, pool, backend="gpu")) as search:
        search.evaluate([(1, 0)])
        search.extend([Chem.MolFromSmiles("CCCF")])
        search.evaluate([(1, 0), (0, 2)])
        assert search.stats["gpu_checked"] == 2
        assert search.stats["gpu_fallback_pairs"] == 0
    first, second = map(json.loads, fake_device.read_text().splitlines())
    assert first[0] == second[0]
    assert first[1:] == [2, [[1, 0]]]
    assert second[1:] == [3, [[0, 2]]]


@pytest.mark.parametrize(
    "mode,event,detail",
    [
        ("error", "gpu_backend_errors", "queue overflow"),
        ("exit", "gpu_worker_exits", "worker"),
        ("hang", "gpu_batch_timeouts", "timeout"),
    ],
)
def test_gpu_failure_keeps_completed_chunks_and_disables_worker(
    fake_device, monkeypatch, mode, event, detail
):
    monkeypatch.setenv("FAKE_DEVICE", mode)
    monkeypatch.setattr(gpu, "_HOST_BATCH", 1)
    mols = [Chem.MolFromSmiles(s) for s in ["CCCO", "CCCN", "CCCF"]]
    processes = []
    launch = gpu.subprocess.Popen

    def record_worker(*args, **kwargs):
        processes.append(launch(*args, **kwargs))
        return processes[-1]

    monkeypatch.setattr(gpu.subprocess, "Popen", record_worker)
    with ThreadPoolExecutor(2) as pool, closing(Search(mols, 1, pool, backend="gpu")) as search:
        if mode == "hang":
            # Don't subject the first successful native call to the deliberately
            # short timeout used to interrupt the second call.
            search.evaluate([(0, 1)])
            search.gpu.batch_timeout = 1
        with pytest.warns(RuntimeWarning, match=detail) as warnings:
            search.evaluate([(0, 1), (0, 2), (1, 2)])
        assert len(warnings) == 1
        search.extend([Chem.MolFromSmiles("CCCBr")])
        search.evaluate([(0, 3)])
        assert search.stats[event] == 1
        assert search.stats["gpu_fallback_pairs"] == 3
        assert search.stats["gpu_requested"] == 4
        assert search.stats["gpu_checked"] == 1
        assert search.results[0, 1].method == "gpu_checked"
        assert all(result.size == 3 and not result.timeout for result in search.results.values())
        timed_out = {p for p, result in search.results.items() if result.any_timeout}
        assert timed_out == ({(0, 2)} if mode == "hang" else set())
    assert len(fake_device.read_text().splitlines()) == 2
    assert len(processes) == 1 and processes[0].poll() is not None


def test_gpu_startup_deadline(fake_device, monkeypatch):
    monkeypatch.setenv("FAKE_DEVICE", "startup_timeout")
    monkeypatch.setattr(gpu, "_STARTUP_TIMEOUT", 0.1)
    with pytest.raises(RuntimeError, match="GPU MCS unavailable.*timeout"):
        gpu.gpu_search([Chem.MolFromSmiles("C")], [(0, 0)], timeout=1)
    assert not fake_device.exists()


def test_gpu_timeout_releases_captured_output_held_by_helper(fake_device, monkeypatch):
    monkeypatch.setenv("FAKE_DEVICE", "helper")
    launch = subprocess.Popen

    def capture_worker(*args, **kwargs):
        return launch(*args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)

    monkeypatch.setattr(gpu.subprocess, "Popen", capture_worker)
    with closing(gpu.GpuSession(batch_timeout=0.2)) as session:
        session._start()
        worker = session._process
        helper_pid = int(fake_device.read_text())
        try:
            assert os.getpgid(helper_pid) == worker.pid != os.getpgrp()
            with pytest.warns(RuntimeWarning, match="batch timeout"):
                session.search([Chem.MolFromSmiles("C")], [(0, 0)], timeout=1)
            # Even a reaped worker cannot complete communicate() while a helper
            # still holds either end of the application's captured output.
            worker.communicate(timeout=1)
        finally:
            with suppress(ProcessLookupError):
                if os.getpgid(helper_pid) == worker.pid:
                    os.kill(helper_pid, signal.SIGKILL)
            worker.stdout.close()
            worker.stderr.close()


def test_gpu_ipc_deadline_covers_partial_frame_and_stalled_writer():
    channel, worker = socket.socketpair()
    with channel, worker:
        worker.sendall((10).to_bytes(4, "big") + b"{")
        with pytest.raises(TimeoutError):
            gpu._receive(channel, monotonic() + 0.05)
        channel.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        with pytest.raises(TimeoutError):
            gpu._send(channel, {"blob": "a" * 1_000_000}, monotonic() + 0.05)


def test_gpu_cli_fallback_report_and_startup_failure(fake_device, tmp_path, monkeypatch, capsys):
    mol = Chem.AddHs(Chem.MolFromSmiles("O=C(N)c1ccccc1"))
    assert AllChem.EmbedMolecule(mol, randomSeed=12) == 0
    with Chem.SDWriter(str(tmp_path / "ref.sdf")) as writer:
        writer.write(mol)
    (tmp_path / "input.csv").write_text(
        "ID,SMILES\nR,NC(=O)c1ccccc1\nA,NC(=O)c1ccc(F)cc1\nB,NC(=O)c1ccc(Cl)cc1\n"
    )
    (tmp_path / "pocket.pdb").write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   6.000  1.00  0.00           C  \nEND\n"
    )
    out = tmp_path / "results"
    args = [
        "--csv",
        str(tmp_path / "input.csv"),
        "--reference",
        str(tmp_path / "ref.sdf"),
        "--pdb",
        str(tmp_path / "pocket.pdb"),
        "--out",
        str(out),
        "--backend",
        "gpu",
        "--gpu-batch-timeout",
        "17",
        "--conformers",
        "2",
    ]
    monkeypatch.setenv("FAKE_DEVICE", "unavailable")
    assert main(args) == 2
    assert "GPU MCS unavailable" in capsys.readouterr().err
    assert not out.exists()
    monkeypatch.setenv("FAKE_DEVICE", "immediate_error")
    with pytest.warns(RuntimeWarning, match="GPU execution fault"):
        status = main(args)
    assert status == 0
    report = json.loads((out / "report.json").read_text())
    assert report["settings"]["gpu_batch_timeout"] == 17
    stats = report["stats"]
    assert stats["gpu_requested"] == stats["gpu_fallback_pairs"] == 3
    assert stats["gpu_backend_errors"] == 1
    assert "GPU execution fault" in stats["gpu_fallback_reason"]
    assert stats["gpu_checked"] == stats["gpu_batch_timeouts"] == stats["gpu_worker_exits"] == 0


def test_gpu_batch_timeout_settings():
    assert Settings().gpu_batch_timeout == parser().get_default("gpu_batch_timeout") == 60
    for value in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="gpu-batch-timeout"):
            Settings(gpu_batch_timeout=value)


def _inline_backend(monkeypatch, backend):
    monkeypatch.setattr(gpu.GpuSession, "_start", lambda self: None)
    monkeypatch.setattr(
        gpu.GpuSession,
        "_request",
        lambda self, mols, pairs, timeout: _gpu_worker._search_chunk(backend, mols, pairs, timeout),
    )


def test_batched_gpu_candidates(monkeypatch):
    mols = [Chem.MolFromSmiles(s) for s in ["C1CCCCCC1", "C1CCCCC1", "N"]]
    pairs = [(1, 0), (0, 1), (0, 2), (2, 2)]
    calls = []

    def result(pair, atoms, bonds, *, canceled=False):
        return SimpleNamespace(
            pair=pair,
            canceled=canceled,
            num_atoms=len(atoms),
            num_bonds=len(bonds),
            atom_mapping=np.array(atoms, dtype=np.int32).reshape(-1, 2),
            bond_mapping=np.array(bonds, dtype=np.int32).reshape(-1, 2),
        )

    def find_mcs(table, **kwargs):
        assert table is mols
        calls.append(kwargs)
        if len(calls) == 1:
            # The smaller ring maps to a path. Its closure bond is absent.
            atoms = [(i, i + 1) for i in range(6)]
            bonds = atoms[:-1]
            return [
                result((1, 0), atoms, bonds),
                result((0, 1), [(1, 0), (2, 1)], [(1, 0)], canceled=True),
            ]
        return [result((0, 2), [], []), result((2, 2), [(0, 0)], [])]

    _inline_backend(monkeypatch, find_mcs)
    monkeypatch.setattr(gpu, "_HOST_BATCH", 2)
    output = gpu.gpu_search(mols, pairs, timeout=3)
    assert [call["pairs"] for call in calls] == [pairs[:2], pairs[2:]]
    for call in calls:
        assert call["mode"] == "pairs" and call["timeout_seconds"] == 3
        assert call["require_gpu"] and call["batch_size"] > 0
        assert call["atom_compare"] == "elements" and call["bond_compare"] == "order_exact"
        assert call["match_formal_charge"] and call["ring_matches_ring_only"]
    assert set(output) == {(1, 0), (2, 2)}
    assert output.timeouts == {(0, 1)}
    query = Chem.MolFromSmarts(output[1, 0])
    assert (query.GetNumAtoms(), query.GetNumBonds()) == (6, 5)
    assert all(mol.HasSubstructMatch(query) for mol in mols[:2])
    assert mols[2].HasSubstructMatch(Chem.MolFromSmarts(output[2, 2]))


def test_gpu_missing_dependency(fake_device, monkeypatch):
    monkeypatch.setenv("FAKE_DEVICE", "unavailable")
    assert not gpu.gpu_available()
    with pytest.raises(RuntimeError, match="GPU MCS unavailable.*missing library"):
        gpu.gpu_search([Chem.MolFromSmiles("C")], [(0, 0)], timeout=1)
    assert gpu.gpu_search([], [], timeout=1) == {}


def test_gpu_invalid_rows_do_not_enter_rdkit(monkeypatch):
    mols = [Chem.MolFromSmiles("CCCO") for _ in range(4)]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2)]

    def result(pair, atoms, bonds):
        return SimpleNamespace(
            pair=pair,
            canceled=False,
            num_atoms=3,
            num_bonds=2,
            atom_mapping=np.array(atoms),
            bond_mapping=np.array(bonds),
        )

    def backend(*args, **kwargs):
        atoms = [(0, 0), (1, 1), (2, 2)]
        bonds = [(0, 0), (1, 1)]
        return [
            result((0, 1), [(0, 0), (1, 1), (2, 1)], bonds),
            result((0, 2), [(0, 0), (1, 1), (5, 2)], bonds),
            result((0, 3), atoms, [(0, 1), (1, 0)]),
            result((1, 2), atoms, bonds),
        ]

    _inline_backend(monkeypatch, backend)
    assert set(gpu.gpu_search(mols, pairs, timeout=2)) == {(1, 2)}


def test_gpu_real_device():
    mols = [Chem.MolFromSmiles(s) for s in ["Cc1ccccc1", "Oc1ccccc1", "Cc1ccc(F)cc1"]]
    try:
        candidates = gpu.gpu_search(mols, [(1, 0), (2, 0)], timeout=5)
    except gpu.GpuDeviceUnavailable as exc:
        if os.environ.get("FASTMAPPER_TEST_GPU") == "1":
            raise
        pytest.skip(str(exc))
    assert set(candidates) == {(1, 0), (2, 0)}
    ring = Chem.MolFromSmarts(candidates[1, 0])
    assert (ring.GetNumAtoms(), ring.GetNumBonds()) == (6, 6)
    assert Chem.MolFromSmarts(candidates[2, 0]).GetNumAtoms() == 7
    for (i, j), smarts in candidates.items():
        query = Chem.MolFromSmarts(smarts)
        assert mols[i].HasSubstructMatch(query)
        assert mols[j].HasSubstructMatch(query)

    # This pair stalled in nvMolKit 0.8.0 on Blackwell. A native success or
    # recorded CPU recovery must both preserve the validated correspondence.
    review = [Chem.MolFromSmiles(s) for s in ["CC(=O)N1CCC(OC)CC1C", "CCC1CCN(C(C)=O)CC1OC"]]
    with (
        ThreadPoolExecutor(1) as pool,
        closing(Search(review, 1, pool, backend="gpu", gpu_batch_timeout=10)) as search,
    ):
        cpu = Search(review, 1, pool)
        cpu.evaluate([(0, 1)])
        search.evaluate([(0, 1)])
        assert search.results[0, 1].options == cpu.results[0, 1].options
        assert search.results[0, 1].size == 9
        assert search.stats["gpu_checked"] + search.stats["gpu_fallback_pairs"] == 1
        if search.gpu.failure:
            assert search.stats[search.gpu.event] == search.stats["gpu_fallback_pairs"] == 1
