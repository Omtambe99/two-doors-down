"""Shared helpers for the France-overhaul step-1 agent (A3 normalization): threads, logging, paths, inputs.

Report: eda_outputs/07_france_overhaul/a_norm_french_normalization.md
Log:    eda_outputs/07_france_overhaul/a_norm.log   (one line per run: start | end | seconds | what | status | numbers |
                                                     outputs | peak RSS)
Work:   data_cache/fr/ovh/a_*                       (this agent's files only)
Threads: OVH_THREADS (default 5) -> polars / rapidfuzz / LightGBM / sparse_dot_topn (set before any heavy import).
"""
from __future__ import annotations

import os

OVH_THREADS = os.environ.get("OVH_THREADS", "5")
for _v in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "BLOCKING_THREADS", "V1_THREADS", "V1B_THREADS", "V11_THREADS",
           "BV0_THREADS", "S2_THREADS", "RAYON_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = OVH_THREADS

import datetime as _dt  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
import psutil  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data_cache"
WORK = CACHE / "fr" / "ovh"
WORK.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "eda_outputs" / "07_france_overhaul"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "a_norm.log"
RESJ = OUT / "a_norm_results.json"
P03 = CACHE / "v1" / "p" / "op_t03"
FR = "France"
RAW = ["entity_id", "business_name", "business_address", "country"]
NORM_ALL = ["entity_id", "country", "name_clean", "name_core", "name_sorted", "legal_form", "name_alt",
            "name_is_domain", "name_is_handle", "name_script", "name_latin", "addr_clean", "addr_tokens",
            "house_number", "addr_numbers", "state_code", "city", "addr_empty"]
TAU = {"US": (0.58, 0.75), "India": (0.49, 0.73), "France": (0.49, 0.74)}   # v1.1 t03 (output_v11)
N_S1 = {"US": 663_106, "India": 809_986, "France": 259_452}


def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


class _Mem:
    def __init__(self):
        self.peak = 0.0
        self._th = None

    def start(self):
        if self._th is None:
            self._th = threading.Thread(target=self._loop, daemon=True)
            self._th.start()

    def _loop(self):
        p = psutil.Process()
        while True:
            self.peak = max(self.peak, p.memory_info().rss / 1e9)
            time.sleep(0.3)


MEM = _Mem()


def say(*a):
    print(f"[{now()} rss={rss_gb():.1f}G]", *a, flush=True)


class Run:
    """with Run('what') as r: r.nums[k] = v; r.outs.append(path) -> one line in a_norm.log."""

    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def __enter__(self):
        MEM.start()
        MEM.peak = rss_gb()
        self.start, self.t0 = now(), time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        nums = "; ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        line = (f"{self.start} | {now()} | {time.time() - self.t0:.0f}s | {self.what} | {status} | {nums} | out: "
                f"{', '.join(self.outs) if self.outs else '-'} | peak_rss {MEM.peak:.1f}G threads {OVH_THREADS}\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status)
        return False


def load_res() -> dict:
    return json.loads(RESJ.read_text(encoding="utf-8")) if RESJ.exists() else {}


def save_res(upd: dict):
    r = load_res()
    r.update(upd)
    RESJ.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


def rel(p) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


def load_france(cols: list[str] | None = None, raw: bool = True) -> dict:
    """France rows of the test caches: n1 / npool (norm columns; pool = S2 then S3 in file order + src), r1 / rpool
    (raw).  Same row order as baseline_v0.load_test_country / baseline_v1.frames_test."""
    cols = NORM_ALL if cols is None else list(dict.fromkeys(["entity_id", "country"] + cols))
    n1 = pl.read_parquet(CACHE / "norm_test_s1.parquet", columns=cols).filter(pl.col("country") == FR)
    npool = pl.concat([pl.read_parquet(CACHE / f"norm_test_{s}.parquet", columns=cols).filter(pl.col("country") == FR)
                       .with_columns(src=pl.lit(s.upper())) for s in ("s2", "s3")])
    out = {"n1": n1, "npool": npool}
    if raw:
        r1 = pl.read_parquet(CACHE / "test_s1.parquet", columns=RAW).filter(pl.col("country") == FR)
        rpool = pl.concat([pl.read_parquet(CACHE / f"test_{s}.parquet", columns=RAW).filter(pl.col("country") == FR)
                           for s in ("s2", "s3")])
        assert n1["entity_id"].equals(r1["entity_id"]) and npool["entity_id"].equals(rpool["entity_id"])
        out.update(r1=r1, rpool=rpool)
    return out


def patched_france(steps, verbose: bool = True) -> tuple[dict, dict]:
    """France inputs after the ovh layer: n1 / npool (norm + EXTRA_COLUMNS) and r1 / rpool (raw after the pre-pass)."""
    from src.france import ovh_fr_norm as O
    inp = load_france()
    info: dict = {}
    if not steps:
        return inp, info
    ctx = O.build_context(inp["r1"], inp["rpool"], inp["n1"]["city"])
    info.update(type_map=len(ctx["type_map"]), city_map=len(ctx["city_map"]))
    n1, r1, i1 = O.apply_layer(inp["r1"], steps, ctx, norm=inp["n1"])
    src = inp["npool"]["src"]
    npool, rpool, ip = O.apply_layer(inp["rpool"], steps, ctx, norm=inp["npool"].drop("src"))
    info.update({f"s1_{k}": v for k, v in i1.items()}, **{f"pool_{k}": v for k, v in ip.items()})
    if verbose:
        say("layer", steps, info)
    return {"n1": n1, "npool": npool.with_columns(src=src), "r1": r1, "rpool": rpool, "ctx": ctx}, info
