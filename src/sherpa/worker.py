"""Threads that work through the inbox."""

from __future__ import annotations

import logging
import threading
from datetime import timedelta
from typing import TYPE_CHECKING

from sherpa.agent.loop import StoppedError
from sherpa.places import HeldError

if TYPE_CHECKING:
    from sherpa.jobs import Jobs
    from sherpa.models import Job
    from sherpa.store import Store

logger = logging.getLogger(__name__)

MAX_TRIES = 3
MAX_STARTS = 10  # counts the times the program died in the middle too
FIRST_WAIT = timedelta(seconds=10)


class Worker:
    """Runs several jobs at once, but only one per person."""

    def __init__(self, store: Store, jobs: Jobs, *, threads: int = 4) -> None:
        self._store = store
        self._jobs = jobs
        self._count = threads
        self._threads: list[threading.Thread] = []
        self._stopping = threading.Event()
        self._wake = threading.Event()

    def start(self) -> None:
        returned = self._store.recover_jobs()
        if returned:
            logger.info("Picking up %d jobs that were cut short", returned)
        for i in range(self._count):
            thread = threading.Thread(target=self._loop, name=f"worker-{i + 1}")
            thread.start()
            self._threads.append(thread)

    def wake(self) -> None:
        """There's something new, don't wait for the next look."""
        self._wake.set()

    def stop(self) -> None:
        """Finish what's running and stop. What's waiting stays for next time."""
        self._stopping.set()
        self._wake.set()
        for thread in self._threads:
            thread.join(timeout=30)

    def _loop(self) -> None:
        while not self._stopping.is_set():
            try:
                worked = self.run_next()
            except Exception:
                logger.exception("The inbox can't be read")
                worked = False
            if not worked:
                self._wake.wait(timeout=1)
                self._wake.clear()
        self._store.close()

    def _give_up(self, job: Job, error: str) -> None:
        """Tell the person first. The other way around, a crash in between would leave
        them waiting for an answer that never comes."""
        try:
            self._jobs.after_failure(job)
        except Exception:
            logger.exception("Couldn't tell them about the failure either")
        self._store.finish_job(job.id, "failed", error)

    def run_next(self) -> bool:
        """Do one job. False means there was nothing to do."""
        job = self._store.claim_job()
        if job is None:
            return False
        if job.tries > MAX_STARTS:  # it brings the whole program down every time
            self._give_up(job, "Sherpa stopped while working on this, again and again")
            return True
        try:
            self._jobs.run(job)
        except HeldError:
            self._jobs.while_held(job)
            self._store.hold_job(job.id)
        except StoppedError:
            self._store.finish_job(job.id, "stopped")
        except Exception as e:
            logger.exception("%s failed on try %d", job.key, job.tries)
            error = f"{type(e).__name__}: {e}"[:500]
            if job.tries < MAX_TRIES:
                self._store.retry_job(job.id, after=FIRST_WAIT * job.tries, error=error)
                return True
            self._give_up(job, error)
        else:
            self._store.finish_job(job.id)
        return True
