"""cf (cheap filter) chain: shared paths / logging.  Everything written goes to data_cache/t01/cf/, src/cf/,
eda_outputs/18_cf.* and upload_queue/40_CF_REC_BM_FRBM/.  Existing op outputs are read only.
Import this BEFORE anything that imports src.v1.t01_x_common (it sets T01_VARIANT=cf and T01_LOG)."""
from __future__ import annotations

import os

os.environ["T01_VARIANT"] = "cf"                 # t01_x_common's own outputs (json/dirs) go to data_cache/t01/cf/
os.environ["T01_LOG"] = os.path.join("eda_outputs", "18_cf.log")
os.environ.setdefault("T01_THREADS", os.environ.get("CF_THREADS", "12"))

from src.v1 import t01_x_common as C  # noqa: E402,I001

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

K = ["s1_id", "rec_id"]
ROOT = C.ROOT
T01 = C.T01_REAL
CF = T01 / "cf"
ORIG_D = T01 / "op_t01full_ce2x"              # stage-1 models, oof, valpred, pred_test (read only)
ORIG_RC = T01 / "rc_op_t01full_ce2x"          # rc features / models / val preds (read only)
DR = T01 / "op_t01full"                        # training rows (read only)
P = C.P                                        # data_cache/v1/p (val rows rows_<U>, pruner)
EXTRAS_ORIG = [T01 / "ce_extra_t01_full.parquet", T01 / "cexl_extra_t01.parquet"]
LOG = ROOT / "eda_outputs" / "18_cf.log"
RES = ROOT / "eda_outputs" / "18_cf_results.json"
UNIVERSES = ("US_A", "US_B", "IN")
EXTRA_COLS = ["ce", "ce_gap_q", "cexl", "cexl_gap_q"]
CF.mkdir(parents=True, exist_ok=True)


def say(*a):
    print(f"[{C.now()} rss={C.rss_gb():.1f}G]", *a, flush=True)


def log(msg: str):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{C.now()} | {msg}\n")
    say(msg)


def res_set(path: list[str], value):
    r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    d = r
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value
    tmp = RES.with_name(RES.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, RES)


def res_get(path: list[str], default=None):
    d = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


class Step:
    def __init__(self, what):
        self.what = what

    def __enter__(self):
        self.t0 = time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        st = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        log(f"{self.what} | {st} | {time.time() - self.t0:.0f}s | peak-now rss {C.rss_gb():.1f}G")
        return False


def s1_feats() -> list[str]:
    import lightgbm as lgb
    return lgb.Booster(model_file=str(ORIG_D / "s1_full.txt")).feature_name()


def cheap_feats() -> list[str]:
    return [f for f in s1_feats() if f not in EXTRA_COLS]
