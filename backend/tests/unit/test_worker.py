import signal
import subprocess
import sys

import pytest


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_worker_logs_idle_and_exits_cleanly_on_signal(sig):
    proc = subprocess.Popen([sys.executable, "-m", "rag_eval.worker"], stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stderr is not None
        assert "worker started, idle" in proc.stderr.readline()
        proc.send_signal(sig)
        assert proc.wait(timeout=5) == 0
    finally:
        proc.kill()
