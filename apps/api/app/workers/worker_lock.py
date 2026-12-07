import errno
import os

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class WorkerAlreadyRunningError(RuntimeError):
    """Raised when another worker holds the process lock."""


@contextmanager
def acquire_worker_lock(path: Path) -> Iterator[None]:
    """
    Acquire an exclusive, non-blocking worker process lock.

    Supports Windows and POSIX systems. The operating system
    releases the lock when the process exits.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a+b") as lock_file:
        lock_file.seek(0, os.SEEK_END)

        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()

        lock_file.seek(0)

        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(
                    lock_file.fileno(),
                    msvcrt.LK_NBLCK,
                    1,
                )
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN):
                    raise WorkerAlreadyRunningError(
                        f"Another worker holds the lock: {path}"
                    ) from exc
                raise

            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(
                    lock_file.fileno(),
                    msvcrt.LK_UNLCK,
                    1,
                )

        elif os.name == "posix":
            import fcntl

            try:
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            except BlockingIOError as exc:
                raise WorkerAlreadyRunningError(
                    f"Another worker holds the lock: {path}"
                ) from exc

            try:
                yield
            finally:
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_UN,
                )

        else:
            raise RuntimeError(
                f"Unsupported operating system: {os.name}"
            )