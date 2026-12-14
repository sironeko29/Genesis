"""Run the UI suites against a throwaway server, never a user's active world."""
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from werkzeug.serving import make_server

from genesis.runtime import Runtime
from genesis.server import create_app


def main():
    tests = Path(__file__).resolve().parents[1] / "tests"
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory(prefix="genesis-ui-") as scratch:
        directory = Path(scratch)
        (directory / "artifacts").mkdir()
        runtime = Runtime(directory / "worlds")
        try:
            with make_server("127.0.0.1", 0, create_app(runtime), threaded=True) as server:
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()
                try:
                    deadline = time.monotonic() + 60
                    while not runtime.snapshot().get("run_id"):
                        if time.monotonic() > deadline or not runtime.process.is_alive():
                            raise RuntimeError("Training worker unavailable")
                        time.sleep(0.1)
                    env = dict(os.environ, GENESIS_TEST_URL=f"http://127.0.0.1:{server.server_port}",
                               PYTHONUTF8="1")
                    python = os.getenv("GENESIS_BROWSER_PYTHON", sys.executable)
                    for suite in ("browser_v02", "browser_v03", "browser_v031"):
                        subprocess.run([python, str(tests / f"{suite}.py")], cwd=directory,
                                       env=env, check=True, timeout=240)
                        print(f"{suite} passed", flush=True)
                finally:
                    server.shutdown()
                    worker.join()
        finally:
            runtime.close()


if __name__ == "__main__":
    main()
