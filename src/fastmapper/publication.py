"""Publish an engine bundle first, then its recoverable shared charge file."""

import errno
import json
import os
from contextlib import contextmanager
from hashlib import file_digest


@contextmanager
def engine_lock(root, engine):
    """Lock an inode for this engine. Closing the descriptor releases it even on exit."""
    path = root / f".{engine}.lock"
    if path.is_symlink():
        raise ValueError(f"Refusing symlink at {path}")
    # Never unlink the file. A concurrent process could still hold its inode.
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise FileExistsError(f"{engine} preparation is already running in {root}") from exc
        yield


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def share_charges(source, destination):
    """Keep exclusive creation even where hard links cannot cross a mount."""
    destination.parent.mkdir(exist_ok=True)
    try:
        os.link(source, destination)
        return
    except OSError as exc:
        if exc.errno not in (
            errno.EXDEV,
            errno.ENOTSUP,
            errno.EOPNOTSUPP,
            errno.ENOSYS,
            errno.EPERM,
            errno.EACCES,
            errno.EMLINK,
        ):
            raise
    content = source.read_bytes()
    with destination.open("xb") as stream:
        created = os.fstat(stream.fileno())
        try:
            stream.write(content)
            stream.flush()
            if destination.read_bytes() != content:
                raise OSError(f"Failed to verify copied charges at {destination}")
        except BaseException:
            if os.path.samestat(created, destination.lstat()):
                destination.unlink()
            raise


def recover_charges(target, shared, manifest, platform, smoke):
    """Only repair a missing secondary file from a matching completed transaction."""
    report_path = target / "report.json"
    if not report_path.is_file() or report_path.is_symlink() or shared.exists():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    source = target / "charges.json"
    if not isinstance(report, dict) or not report.get("prepared") or "charges_sha256" not in report:
        return None
    if (
        report["engine"] != target.name
        or report["production_platform"] != platform
        or report["smoke_requested"] != smoke
        or report["input_sha256"] != manifest["sha256"]
        or digest(target.parent / "common/manifest.json") != report["manifest_sha256"]
        or source.is_symlink()
        or digest(source) != report["charges_sha256"]
    ):
        raise ValueError(f"Cannot recover {target.name} charges: settings or checksum mismatch")
    if report.get("receptor") is not None:
        # Native launchers depend on these files even after a successful preflight.
        checks = json.loads((target / "validated.json").read_text(encoding="utf-8"))
        if not isinstance(checks, dict) or not checks:
            raise ValueError(f"Invalid validation record for {target.name}")
        for name, expected in checks.items():
            path = target / name
            if not path.resolve().is_relative_to(target) or digest(path) != expected:
                raise ValueError(f"Changed {target.name} input during recovery: {name}")
    share_charges(source, shared)
    return report
