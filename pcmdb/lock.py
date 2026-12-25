"""A lock file that lets one process at a time write to a PCMDB directory.

The operating system releases the lock when the process ends, even after a
crash, so a leftover ``pcmdb.lock`` file never blocks the next start.
"""

from __future__ import annotations

import os

if os.name == "nt":
    import msvcrt

    def _lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class PCMDBLocked(RuntimeError):
    """The store is already open for writing."""


class PCMDBReadOnly(RuntimeError):
    """A write was tried on a read-only or closed store."""


class StoreLock:
    def __init__(self, directory: str):
        self._fd: int | None = os.open(os.path.join(directory, "pcmdb.lock"),
                                       os.O_RDWR | os.O_CREAT)
        try:
            _lock(self._fd)
        except OSError:
            os.close(self._fd)
            self._fd = None
            raise PCMDBLocked(f"PCMDB at {directory} is already open for writing "
                              "(is the agent running?)") from None

    def release(self) -> None:
        if self._fd is not None:
            try:
                _unlock(self._fd)
            finally:
                os.close(self._fd)
                self._fd = None
