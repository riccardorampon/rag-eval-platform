import logging
import signal
import threading

log = logging.getLogger("rag_eval.worker")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    log.info("worker started, idle")
    while not stop.wait(2):
        pass
    log.info("worker stopped")


if __name__ == "__main__":
    main()
