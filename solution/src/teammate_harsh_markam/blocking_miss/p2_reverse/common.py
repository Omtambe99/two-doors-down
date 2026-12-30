"""Shared paths/constants for pipeline P2."""
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_cache"
WORK = DATA / "p2"
OUT = ROOT / "eda_outputs"
LOGS = ROOT / "logs"
WORK.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
SEED = 20260925
THREADS = int(os.environ.get("P2_THREADS", "16"))


class Timer:
    def __init__(self, log_path=None):
        self.t0 = time.time()
        self.log_path = log_path

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')} +{time.time() - self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
