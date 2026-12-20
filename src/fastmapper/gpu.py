"""Isolate optional GPU candidate generation from the CPU planning process."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import warnings
from contextlib import closing, suppress
from pathlib import Path
from time import monotonic, sleep

from rdkit import Chem

_HOST_BATCH = 4096
_STARTUP_TIMEOUT = 60
_MAX_FRAME = 64 * 1024 * 1024


class GpuDeviceUnavailable(RuntimeError):
    """The worker ran but found no supported device or optional installation."""


class Candidates(dict):
    """SMARTS by requested pair, keeping timeout diagnostics across CPU retries."""

    def __init__(self):
        super().__init__()
        self.timeouts = set()


def _arm(channel, deadline):
    if deadline is not None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        channel.settimeout(remaining)


def _send(channel, message, deadline=None):
    data = json.dumps(message, separators=(",", ":")).encode()
    if len(data) > _MAX_FRAME:
        raise ValueError("GPU message too large")
    _arm(channel, deadline)
    channel.sendall(len(data).to_bytes(4, "big") + data)


def _receive(channel, deadline=None):
    # Readiness alone doesn't guarantee receipt of a complete frame. Use the
    # same absolute deadline for every partial read, including the header.
    def read(size):
        data = bytearray()
        while len(data) < size:
            _arm(channel, deadline)
            block = channel.recv(size - len(data))
            if not block:
                raise EOFError
            data.extend(block)
        return data

    size = int.from_bytes(read(4), "big")
    if size > _MAX_FRAME:
        raise ValueError("GPU message too large")
    message = json.loads(read(size))
    if not isinstance(message, dict):
        raise TypeError("Malformed GPU message")
    if "error" in message:
        raise RuntimeError(message["error"])
    return message


class GpuSession:
    """One lazy worker for a search and its appended intermediate ligands."""

    def __init__(self, batch_timeout=60):
        if not 0 < batch_timeout < float("inf"):
            raise ValueError("gpu-batch-timeout must be positive and finite")
        self.batch_timeout = batch_timeout
        self.failure = None
        self.event = None
        self._process = None
        self._channel = None
        self._sent = 0

    def _start(self):
        deadline = monotonic() + _STARTUP_TIMEOUT
        try:
            # pytest and editable checkouts can select a different package from
            # the one installed in site-packages. Keep cwd out of the lookup.
            package = Path(__file__).resolve().parent
            env = os.environ.copy()
            previous = env.get("PYTHONPATH")
            env["PYTHONPATH"] = str(package.parent) + (os.pathsep + previous if previous else "")
            self._channel, child = socket.socketpair()
            with child:
                fd = child.fileno()
                self._process = subprocess.Popen(
                    [sys.executable, "-P", "-m", "fastmapper._gpu_worker", str(fd)],
                    env=env,
                    pass_fds=(fd,),
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            response = _receive(self._channel, deadline)
            if response.get("package") != str(package):
                raise ValueError("FastMapper worker package mismatch")
            if "unavailable" in response:
                raise GpuDeviceUnavailable(response["unavailable"])
            if response.get("ready") is not True:
                raise ValueError("Invalid GPU startup response")
        except BaseException as exc:
            self.close(force=True)
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, TimeoutError):
                reason = f"startup timeout after {_STARTUP_TIMEOUT:g} s"
            elif isinstance(exc, EOFError):
                reason = "worker exited before initialization"
            else:
                reason = str(exc)
            error = GpuDeviceUnavailable if isinstance(exc, GpuDeviceUnavailable) else RuntimeError
            raise error(f"GPU MCS unavailable: {reason}. See docs/gpu.md") from exc

    def close(self, *, force=False):
        """Close idle workers normally, but never wait indefinitely for CUDA."""
        if self._channel is not None:
            self._channel.close()
            self._channel = None
        process, self._process = self._process, None
        self._sent = 0
        if process is None or process.returncode is not None:
            return
        if not force:
            try:
                process.wait(timeout=0.5)
                return
            except subprocess.TimeoutExpired:
                pass
        # start_new_session makes the worker PID its private group ID. Keep
        # that PID unreaped until both signals have gone out. A helper can
        # ignore TERM and keep captured stdout/stderr open after the worker exits.
        try:
            os.killpg(process.pid, signal.SIGTERM)
            sleep(0.1)
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            # macOS can return EPERM for a group with only an exited leader.
            if process.poll() is None:
                raise
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=0.5)

    def _request(self, mols, pairs, timeout):
        deadline = monotonic() + self.batch_timeout
        _send(
            self._channel,
            {
                "mols": [mol.ToBinary().hex() for mol in mols[self._sent :]],
                "pairs": pairs,
                "timeout": timeout,
            },
            deadline,
        )
        rows = _receive(self._channel, deadline).get("rows")
        if (
            not isinstance(rows, list)
            or len(rows) > len(pairs)
            or any(value is not None and not isinstance(value, str) for value in rows)
        ):
            raise ValueError("Malformed GPU batch response")
        self._sent = len(mols)
        return rows

    def search(self, mols, pairs, *, timeout):
        candidates = Candidates()
        if not pairs or self.failure:
            return candidates
        if self._process is None:
            self._start()
        for start in range(0, len(pairs), _HOST_BATCH):
            chunk = pairs[start : start + _HOST_BATCH]
            try:
                rows = self._request(mols, chunk, timeout)
            except (EOFError, OSError, RuntimeError, TypeError, ValueError, OverflowError) as exc:
                process = self._process
                self.close(force=True)
                if isinstance(exc, TimeoutError):
                    self.event = "gpu_batch_timeouts"
                    reason = f"batch timeout after {self.batch_timeout:g} s"
                    candidates.timeouts.update(chunk)
                elif isinstance(exc, (EOFError, OSError)):
                    self.event = "gpu_worker_exits"
                    reason = f"worker communication failed (exit {process.returncode})"
                else:
                    self.event = "gpu_backend_errors"
                    reason = str(exc)
                self.failure = f"GPU MCS batch starting at pair {chunk[0]} failed: {reason}"
                warnings.warn(
                    f"{self.failure}. Remaining pairs require CPU search.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            for pair, smarts in zip(chunk, rows):
                if smarts is None:
                    candidates.timeouts.add(pair)
                elif smarts:
                    candidates[pair] = smarts
        return candidates


def gpu_available() -> bool:
    """Check library and CUDA availability in a disposable worker."""
    with closing(GpuSession()) as session:
        try:
            session._start()
        except RuntimeError:
            return False
        return True


def gpu_search(
    mols: list[Chem.Mol], pairs: list[tuple[int, int]], *, timeout: int, batch_timeout: float = 60
) -> dict[tuple[int, int], str]:
    """Return only completed candidates in requested orientation for CPU validation."""
    with closing(GpuSession(batch_timeout)) as session:
        return session.search(mols, pairs, timeout=timeout)
