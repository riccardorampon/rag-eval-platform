"""The worker process: one at a time (Postgres advisory lock), polling rag_eval.jobs for work."""

import logging
import signal
import threading
import time

from sqlalchemy import Connection, select, text
from sqlalchemy.orm import Session

from rag_eval import jobs, llm

log = logging.getLogger("rag_eval.worker")

POLL_SECONDS = 2
WORKER_LOCK = 0x7261675F6A6F6273  # pg_try_advisory_lock key ("rag_jobs"); held for the worker's whole life


def try_worker_lock(conn: Connection) -> bool:
    """Session-level: released only when the Postgres connection closes, not when it goes back to a pool."""
    return bool(conn.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": WORKER_LOCK}))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # The handlers set `stop`; this thread only reads it (is_set) and never blocks in stop.wait(): a signal arriving
    # while wait() holds the Event's lock would run set() on the same thread and deadlock on that lock.
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    client = llm.connect()

    from rag_eval.db import engine

    # AUTOCOMMIT: neither the lock nor the per-loop ping leaves this connection idle in a transaction.
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as lock_conn:
        log.info("worker started")
        waiting = False
        while not try_worker_lock(lock_conn):
            if not waiting:
                log.info("waiting for the worker lock (another worker is running)")
                waiting = True
            time.sleep(POLL_SECONDS)
            if stop.is_set():
                log.info("worker stopped")
                return
        # Holding the lock, this is the only worker: any `running` job is an orphan and claim() resumes it.
        while not stop.is_set():
            lock_conn.execute(select(1))  # Postgres restarted = lock gone: raise and exit non-zero
            with Session(engine) as session:
                claimed = jobs.run_once(session, client, stop)
            if not claimed:
                time.sleep(POLL_SECONDS)
    log.info("worker stopped")


if __name__ == "__main__":
    main()
