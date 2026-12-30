"""A-adv (France overhaul, user step 5): shared paths, thread settings and the one-line-per-run logger.

Thread settings must be in the environment BEFORE src.baseline_v1 / src.baseline_v11 are imported (they copy
V11_THREADS / V1B_THREADS into every *_THREADS variable at import), so every ovh_adv_* script imports this module first.
Work files: data_cache/fr/ovh/adv/.  Log: eda_outputs/07_france_overhaul/a_adv.log.
"""
from __future__ import annotations

import os

THREADS = os.environ.get("OVH_ADV_THREADS", "6")
for _v in ("V11_THREADS", "V1B_THREADS", "V1_THREADS", "BV0_THREADS", "S2_THREADS", "POLARS_MAX_THREADS",
           "OMP_NUM_THREADS", "BLOCKING_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = THREADS
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import datetime as _dt  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import psutil  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORK = ROOT / "data_cache" / "fr" / "ovh" / "adv"
WORK.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "eda_outputs" / "07_france_overhaul"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "a_adv.log"
RES = OUT / "a_adv_results.json"
TAB = OUT / "a_adv_tables"
TAB.mkdir(exist_ok=True)

OP = "t03"
TAU = {"US": (0.58, 0.75), "India": (0.49, 0.73), "France": (0.49, 0.74)}   # v1.1 t03 (05b_results.json)
COUNTRIES = ("France", "US", "India")


def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


class _Mem:
    def __init__(self):
        self.peak = self.run_peak = 0.0
        self._th = None

    def start(self):
        if self._th is None:
            self._th = threading.Thread(target=self._loop, daemon=True)
            self._th.start()

    def _loop(self):
        p = psutil.Process()
        while True:
            r = p.memory_info().rss / 1e9
            self.peak, self.run_peak = max(self.peak, r), max(self.run_peak, r)
            time.sleep(0.5)

    def reset(self):
        self.run_peak = rss_gb()


MEM = _Mem()


def say(*a):
    print(f"[{now()} rss={rss_gb():.1f}G]", *a, flush=True)


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


def load_res() -> dict:
    return json.loads(RES.read_text()) if RES.exists() else {}


def res_set(path: list[str], value):
    r = load_res()
    d = r
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value
    RES.write_text(json.dumps(r, indent=1, default=float))


class Run:
    """with Run('what') as r: r.nums[k] = v; r.outs.append(path) -> one line in a_adv.log:
    start | end | seconds | what | OK/FAILED | numbers | outputs | peak RSS."""

    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def __enter__(self):
        MEM.start()
        MEM.reset()
        self.start, self.t0 = now(), time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        line = (f"{self.start} | {now()} | {sec:.0f}s | {self.what} | {status} | {nums} | "
                f"out: {', '.join(self.outs) if self.outs else '-'} | peak_rss {MEM.run_peak:.1f}G\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status, f"{sec:.0f}s")
        return False
