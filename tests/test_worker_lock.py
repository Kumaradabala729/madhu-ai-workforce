import subprocess
import sys
import time
import pytest

from app.workers.worker_lock import (
    WorkerAlreadyRunningError,
    acquire_worker_lock,
)


def test_worker_lock_creates_lock_file(tmp_path):
    lock_path = tmp_path / "worker.lock"

    with acquire_worker_lock(lock_path):
        assert lock_path.is_file()

    assert lock_path.is_file()


def test_worker_lock_creates_parent_directory(tmp_path):
    lock_path = tmp_path / "logs" / "worker.lock"

    with acquire_worker_lock(lock_path):
        assert lock_path.parent.is_dir()
        assert lock_path.is_file()


def test_worker_lock_rejects_duplicate_acquisition(tmp_path):
    lock_path = tmp_path / "worker.lock"

    with acquire_worker_lock(lock_path):
        with pytest.raises(WorkerAlreadyRunningError):
            with acquire_worker_lock(lock_path):
                pytest.fail("Duplicate lock was acquired")


def test_worker_lock_can_be_reacquired_after_release(tmp_path):
    lock_path = tmp_path / "worker.lock"

    with acquire_worker_lock(lock_path):
        pass

    with acquire_worker_lock(lock_path):
        assert lock_path.exists()


def test_worker_lock_released_after_exception(tmp_path):
    lock_path = tmp_path / "worker.lock"

    with pytest.raises(RuntimeError, match="Worker failed"):
        with acquire_worker_lock(lock_path):
            raise RuntimeError("Worker failed")

    with acquire_worker_lock(lock_path):
        assert lock_path.exists()


def test_worker_locks_are_independent(tmp_path):
    first_lock = tmp_path / "first.lock"
    second_lock = tmp_path / "second.lock"

    with acquire_worker_lock(first_lock):
        with acquire_worker_lock(second_lock):
            assert first_lock.exists()
            assert second_lock.exists()


def test_worker_lock_supports_existing_file(tmp_path):
    lock_path = tmp_path / "worker.lock"
    lock_path.write_bytes(b"\0")

    with acquire_worker_lock(lock_path):
        assert lock_path.exists()
def test_worker_lock_released_after_process_termination(tmp_path):
    lock_path = tmp_path / "worker.lock"
    ready_path = tmp_path / "worker.ready"

    script = """
import sys
import time

from pathlib import Path
from app.workers.worker_lock import acquire_worker_lock

lock_path = Path(sys.argv[1])
ready_path = Path(sys.argv[2])

with acquire_worker_lock(lock_path):
    ready_path.touch()

    while True:
        time.sleep(1)
"""

    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            str(lock_path),
            str(ready_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        deadline = time.monotonic() + 10

        while not ready_path.exists():
            if process.poll() is not None:
                pytest.fail("Worker process exited unexpectedly")

            if time.monotonic() >= deadline:
                pytest.fail("Worker did not acquire lock in time")

            time.sleep(0.05)

        with pytest.raises(WorkerAlreadyRunningError):
            with acquire_worker_lock(lock_path):
                pytest.fail("Duplicate process acquired lock")

        process.kill()
        process.wait(timeout=10)

        assert process.poll() is not None

        release_deadline = time.monotonic() + 5

        while True:
            try:
                with acquire_worker_lock(lock_path):
                    assert lock_path.exists()

                break

            except WorkerAlreadyRunningError:
                if time.monotonic() >= release_deadline:
                    pytest.fail(
                        "Worker lock was not released within "
                        "5 seconds after process termination"
                    )

                time.sleep(0.05)

    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)