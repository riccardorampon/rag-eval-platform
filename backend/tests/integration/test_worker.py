import os
import signal
import subprocess
import sys

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from rag_eval.worker import try_worker_lock


@pytest.fixture
def lock_engine(db_engine):
    # NullPool: close() really closes, so the session-level lock never leaks into a pooled connection.
    engine = create_engine(db_engine.url, poolclass=NullPool)
    yield engine
    engine.dispose()


def start_worker() -> subprocess.Popen[str]:
    env = os.environ | {"OLLAMA_URL": "http://127.0.0.1:9"}  # never contacted: no job is committed in the test DB
    return subprocess.Popen([sys.executable, "-m", "rag_eval.worker"], stderr=subprocess.PIPE, text=True, env=env)


def test_worker_lock_is_exclusive(lock_engine):
    a, b = lock_engine.connect(), lock_engine.connect()
    try:
        assert try_worker_lock(a) is True
        assert try_worker_lock(b) is False
        a.close()
        assert try_worker_lock(b) is True
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_worker_exits_cleanly_on_signal(db_engine, sig):
    proc = start_worker()
    try:
        assert proc.stderr is not None
        assert "worker started" in proc.stderr.readline()
        proc.send_signal(sig)
        assert proc.wait(timeout=5) == 0
    finally:
        proc.kill()


def test_worker_waits_for_lock(lock_engine):
    with lock_engine.connect() as held:
        assert try_worker_lock(held)
        proc = start_worker()
        try:
            assert proc.stderr is not None
            assert "worker started" in proc.stderr.readline()
            assert "waiting for the worker lock" in proc.stderr.readline()
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=5) == 0
        finally:
            proc.kill()
