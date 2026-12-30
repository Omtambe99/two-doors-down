"""Shared configuration of the t01 downstream chain (tools_t01_chain.ps1): op `t01full_ce2x` = the t03full_ce2x recipe
(baseline_v12full, ce2 + cexl extra features) trained on the t01 kept set (eda_outputs/13_recall_t01.md), then rc, the
production test path at thr 0.01, a NEW candidate file and the staged upload 28_T01_RC_FRV5.

Modules (python -m src.v1.t01_x_<name> <stages>):
  t01_x_features   cexl     merge the incoming xlm-roberta scores of the t01 extra pairs (T01_CEXL_PATH, default
                            data_cache/cexl/t01/ce_extra_cexl_t01.parquet) with the production table
                            data_cache/cexl/ce_extra_cexl.parquet -> data_cache/t01/cexl_extra_t01.parquet
                            (s1_id, rec_id, cexl, cexl_gap_q over the t01 set)
                   ce2test  ce2 model_full on the US/India test extras -> ce2_extra_test.parquet; ce_extra_t01 + these
                            -> data_cache/t01/ce_extra_t01_full.parquet (ce_gap_q over the t01 set incl. test)
  t01_x_train      train_s1,s2,evaluate,compare   op t01full_ce2x (data_cache/t01/op_t01full_ce2x/)
  t01_x_rc         feats,train,eval,gate          rc on it (data_cache/t01/rc_op_t01full_ce2x/); GATE on rc s0 at 30%
  t01_x_test       predict,testfeats,test,testcheck   production test path at thr 0.01 (US, India) + rc test pass
  t01_x_build      candidates,build,stage         new candidate_pairs.tsv, make_variant on top of 25, checks,
                                                  official validator with the new candidate file, README, staging

Environment
  T01_THREADS      CPU threads for every stage (default 12; sets V11_THREADS / RC_THREADS / CE_THREADS / polars)
  T01_CEXL_PATH    incoming cexl file of the extra pairs (see t01_x_features)
  T01_LOG          run log (default eda_outputs/13_t01_chain.log); every stage writes one line per step
  T01_COUNTRIES    test countries rebuilt at t01 (default US,India; France always stays as in file 25)
  T01_CE_DEVICE    cuda (default) | cpu for the ce2 scoring of the test extras
  T01_VARIANT      optional name of a variant tree: every output goes to data_cache/t01/<variant>/ instead of
                   data_cache/t01/ (inputs that the proxy test wrote, i.e. training rows, extra_pairs_*, ce_extra_t01,
                   ce2_extra_val and the t01full_ce2 reference results, are still read from data_cache/t01/).
                   Used by tools_t01nan_chain.ps1 (variant "nanx": cexl missing on the extras, see t01_x_features cexlnan)
  T01_STAGE_NAME   staged folder under upload_queue/ (default 28_T01_RC_FRV5)
  T01_GATE_REF, T01_GATE_MARGIN   the rc gate bar = ref + margin (default 0.990579 + 0.0002)
  T01_SMOKE=1      end-to-end smoke run in T01_SCRATCH (default work/scratch/t01prep/smoke): training rows sampled to
                   T01_SMOKE_Q queries per universe (5000), test S1 sampled to T01_SMOKE_TEST_Q per country (5000;
                   the kept-set identity checks become reports, the record-side pruner context changes on a subset),
                   LightGBM capped at 300 rounds, the staged folder is T01_SCRATCH/28_T01_RC_FRV5.  Nothing under
                   data_cache/t01, data_cache/cexl or upload_queue is written in smoke mode.
Nothing here modifies upload_queue/25*, data_cache/ce*, data_cache/cexl/* (except new files under data_cache/cexl/t01/),
data_cache/v1/p/op_*, data_cache/rc/op_*, data_cache/fr, cloud_ce_xl or output_v11.
"""
from __future__ import annotations

import os

N_THREADS = int(os.environ.get("T01_THREADS", "12"))
for _v in ("T01_THREADS", "V11_THREADS", "RC_THREADS", "CE_THREADS", "V1B_THREADS", "V1_THREADS", "S2_THREADS",
           "BV0_THREADS", "POLARS_MAX_THREADS", "OMP_NUM_THREADS", "BLOCKING_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

K = ["s1_id", "rec_id"]
CACHE = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
P = CACHE / "v1" / "p"
T01_REAL = CACHE / "t01"
SMOKE = os.environ.get("T01_SMOKE", "0") == "1"
SMOKE_Q = int(os.environ.get("T01_SMOKE_Q", "5000"))
SMOKE_TEST_Q = int(os.environ.get("T01_SMOKE_TEST_Q", "5000"))
_SCR_DEFAULT = ROOT / "work" / "scratch" / "t01prep" / "smoke"
SCRATCH = Path(os.environ.get("T01_SCRATCH", str(_SCR_DEFAULT)))
VARIANT = os.environ.get("T01_VARIANT", "").strip()
T01 = SCRATCH if SMOKE else ((T01_REAL / VARIANT) if VARIANT else T01_REAL)    # every output of this chain
OP, REF_OP_CE2, REF_OP_CE2X = "t01full_ce2x", "t01full_ce2", "t03full_ce2x"
THR, CAP = 0.01, 10
D = T01 / f"op_{OP}"                            # models + val / test predictions of the op
DR = (SCRATCH / "op_t01full_smoke") if SMOKE else (T01_REAL / "op_t01full")    # training rows (t01_rows.py)
RCD = T01 / f"rc_op_{OP}"                       # everything rc writes for the op
CE2 = CACHE / "ce2"
CE_T01 = T01_REAL / "ce_extra_t01.parquet"      # ce2 over the t01 set, test rows at t03 (t01_ce.py build)
CE_FULL = T01 / "ce_extra_t01_full.parquet"     # + ce2 on the US/India test extras (t01_x_features ce2test)
CE2_TEST_X = T01 / "ce2_extra_test.parquet"
CEXL_PROD = CACHE / "cexl" / "ce_extra_cexl.parquet"
CEXL_IN = Path(os.environ.get("T01_CEXL_PATH", str(CACHE / "cexl" / "t01" / "ce_extra_cexl_t01.parquet")))
CEXL_T01 = T01 / "cexl_extra_t01.parquet"
EXTRAS = [CE_FULL, CEXL_T01]
RES = T01 / "t01x_results.json"
V12RES = T01 / "v12full_results.json"           # baseline_v12full's private result files (keys per op)
V11RES = T01 / "v12full_v11res.json"
RC_RES = T01 / "rc_results.json"
LOG = Path(os.environ.get("T01_LOG", str(OUT / "13_t01_chain.log")))
COUNTRIES = [c for c in os.environ.get("T01_COUNTRIES", "US,India").split(",") if c]
CE_DEVICE = os.environ.get("T01_CE_DEVICE", "cuda")
CAND_V11 = ROOT / "output_v11" / "candidate_pairs.tsv"
BASE_FILE = ROOT / "upload_queue" / "25_FCXRC_FRV5" / "matching_results.tsv"
STAGE_NAME = os.environ.get("T01_STAGE_NAME", "28_T01_RC_FRV5")
STAGE_DIR = (SCRATCH / STAGE_NAME) if SMOKE else (ROOT / "upload_queue" / STAGE_NAME)
CAND_T01 = T01 / "candidate_pairs.tsv"
SR = ROOT / "6ab10eb3b23ba_student_resource" / "student_resource"
VALIDATOR = SR / "utils" / "validate_submission.py"
GATE_REF = float(os.environ.get("T01_GATE_REF", "0.990579"))      # 24's rc-on-ce2x at 30% thinning
GATE_MARGIN = float(os.environ.get("T01_GATE_MARGIN", "0.0002"))  # gate = ref + margin
REF_MIX = {"t01full_ce2": 0.989754, "t03full_ce2x": 0.989896, "rc_t03full_ce2x_t30": 0.990579,
           "rc_t01full_ce2_t30": 0.990559}
UNIVERSES = ("US_A", "US_B", "IN")
for _d in (T01, D, RCD):
    _d.mkdir(parents=True, exist_ok=True)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rss_gb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e9


def say(*a):
    print(f"[{now()} rss={rss_gb():.1f}G]", *a, flush=True)


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def log_line(text: str):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{now()} | {'[smoke] ' if SMOKE else ''}{text}\n")


# ---------------------------------------------------------------------------------------------------------------------
# results json (one file, keys per stage) + run context (one log line per step)
# ---------------------------------------------------------------------------------------------------------------------
def res_get(path: list[str], default=None):
    d = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def res_set(path: list[str], value):
    r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    d = r
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value
    tmp = RES.with_name(RES.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, RES)


class Run:
    """start | end | seconds | command :: what | OK/FAILED | numbers | out | peak RSS  -> T01_LOG."""

    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_gb())
            self._stop.wait(1.0)

    def __enter__(self):
        self.start, self.t0, self.peak = now(), time.time(), rss_gb()
        self._stop = threading.Event()
        threading.Thread(target=self._sample, daemon=True).start()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        self._stop.set()
        self.peak = max(self.peak, rss_gb())
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        self.sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        cmd = "python -m " + Path(sys.argv[0]).stem.replace("\\", "/") + " " + " ".join(sys.argv[1:])
        line = (f"{self.start} | {now()} | {self.sec:.0f}s | {cmd} :: {'[smoke] ' if SMOKE else ''}[{OP}] {self.what} | "
                f"{status} | {nums} | out: {', '.join(self.outs) if self.outs else '-'} | peak_rss {self.peak:.1f}G\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status, f"{self.sec:.0f}s", f"peak {self.peak:.1f}G")
        return False


# ---------------------------------------------------------------------------------------------------------------------
# baseline_v12full / rc_run configured for the op (the way src/v1/t01_train.py and t01_rc.py drove t01full_ce2)
# ---------------------------------------------------------------------------------------------------------------------
def configure_v12f(extras: bool = True, extra_paths: list[Path] | None = None):
    import src.baseline_v11 as V11
    import src.baseline_v12full as V12F
    V12F.LOG = LOG
    V12F.RES = V12RES
    V12F.V11RES = V11RES
    V12F.configure(variant="ce2x")             # registers op_t03full_ce2x (read only; its dir exists already)
    V12F.OP, V12F.D, V12F.DR, V12F.THR = OP, D, DR, THR
    V12F.V12 = T01 / "v12x"
    V12F._OPDIRS[OP] = D
    V11.OPS[OP] = THR
    if SMOKE:
        V12F.SMOKE = True                      # capped rounds, csv side files into the scratch dir
        V12F.SCRATCH = SCRATCH
        V12F.MAX_ROUNDS = V12F.S2_MAX_ROUNDS = 300
        V11.OUT = SCRATCH
        V11.rel = V12F.rel                     # baseline_v1.rel raises on paths outside the project (scratch op dir)
    D.mkdir(parents=True, exist_ok=True)
    assert all((DR / f"train_rows_{U}.parquet").exists() for U in UNIVERSES), f"t01 training rows missing in {DR}"
    if extras:
        paths = [str(p) for p in (extra_paths or EXTRAS)]
        for p in paths:
            assert Path(p).exists(), f"extra feature file missing: {p}"
        V12F.configure_extras(paths)
    say(f"t01_x configure_v12f: OP={OP} D={D} DR={DR} THR={THR} L2={len(V12F.L2_FEATS)} L3={len(V12F.L3_FEATS)} "
        f"threads={V12F.N_THREADS} smoke={SMOKE} extras={extras}")
    return V12F


def prod_taus() -> dict:
    b = json.loads(V11RES.read_text(encoding="utf-8"))["ops"][OP]["eval"]
    return {"US": tuple(b["tau_US"]), "India": tuple(b["tau_India"])}


def configure_rc():
    from src.v1 import rc_run as RC
    RC.OP, RC.TAG, RC.BAG, RC.FORCE = OP, OP, False, False
    RC.D, RC.RC = D, RCD
    RC.RC.mkdir(parents=True, exist_ok=True)
    RC.EXTRAS = [rel(p) if not SMOKE else str(p) for p in EXTRAS]
    RC.SEEDS, RC.ARM = (0, 1), "s0"
    RC.LOG, RC.RES = LOG, RC_RES
    RC.BASE_FILE, RC.STAGE_DIR = BASE_FILE, STAGE_DIR
    RC.prod_taus = prod_taus
    say(f"t01_x configure_rc: OP={OP} D={RC.D} RC={RC.RC} extras={RC.EXTRAS} threads={RC.N_THREADS}")
    return RC


# ---------------------------------------------------------------------------------------------------------------------
# t01 key sets
# ---------------------------------------------------------------------------------------------------------------------
def t03_test_keys(ctry: str) -> pl.DataFrame:
    """The production t03 test pairs of a country (= output_v11/candidate_pairs.tsv rows of that country)."""
    return pl.read_parquet(P / f"op_{REF_OP_CE2X}" / f"pred_test_{ctry}.parquet", columns=K)


def extra_test_keys(ctry: str) -> pl.DataFrame:
    return pl.read_parquet(T01_REAL / "extra_pairs_test.parquet").filter(pl.col("country") == ctry).select(*K)


def expected_test_keys(ctry: str) -> pl.DataFrame:
    """t01 kept set of a test country = t03 pairs + the t01 extras (13_recall_t01.md section 3.5)."""
    x = pl.concat([t03_test_keys(ctry), extra_test_keys(ctry)])
    assert x.unique().height == x.height, f"{ctry}: an extra pair is a t03 pair"
    if SMOKE:
        x = x.join(smoke_test_ids(ctry), on="s1_id", how="semi")
    return x


# ---------------------------------------------------------------------------------------------------------------------
# smoke helpers
# ---------------------------------------------------------------------------------------------------------------------
def smoke_test_ids(ctry: str) -> pl.DataFrame:
    s1 = (pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "country"])
          .filter(pl.col("country") == ctry).select(s1_id="entity_id").sort("s1_id"))
    return s1.sample(min(SMOKE_TEST_Q, s1.height), seed=0).sort("s1_id")


def smoke_train_rows():
    """DR/train_rows_<U>.parquet = SMOKE_Q sampled training queries of data_cache/t01/op_t01full/train_rows_<U>."""
    assert SMOKE
    DR.mkdir(parents=True, exist_ok=True)
    for U in UNIVERSES:
        out = DR / f"train_rows_{U}.parquet"
        if out.exists():
            continue
        src = T01_REAL / "op_t01full" / f"train_rows_{U}.parquet"
        q = pl.read_parquet(src, columns=["s1_id"]).unique().sort("s1_id").sample(SMOKE_Q, seed=0)
        df = pl.read_parquet(src).join(q, on="s1_id", how="semi")
        df.write_parquet(out)
        say(f"smoke train rows {U}: {df.height:,} rows of {q.height:,} queries -> {out}")


def install_smoke_test_patches():
    """Production test path on a sample of test S1: V.frames_test returns the sampled S1 (+ the records of their union
    pairs), V.build_context sees only their candidate pairs.  Record-side context / frequencies therefore differ from
    production, so the kept set is not expected to equal t03 + extras exactly (reported, not asserted)."""
    assert SMOKE
    import src.baseline_v1 as V
    ft0, bc0 = V.frames_test, V.build_context

    def frames_test(ctry: str):
        s1, pool = ft0(ctry)
        ids = smoke_test_ids(ctry)
        cand = pl.read_parquet(V.V1 / f"cand_test_{ctry}.parquet", columns=K).join(ids, on="s1_id", how="semi")
        s1 = s1.filter(pl.col("entity_id").is_in(ids["s1_id"].implode())).drop("q").with_row_index("q")
        pool = (pool.filter(pl.col("entity_id").is_in(cand["rec_id"].unique().implode())).drop("r")
                .with_row_index("r"))
        say(f"  [smoke] test {ctry}: {s1.height:,} sampled S1, {pool.height:,} records, {cand.height:,} union pairs")
        return s1, pool

    def build_context(cand, s1, pool, info=None):
        cand = (cand.join(s1.select(s1_id="entity_id"), on="s1_id", how="semi")
                .join(pool.select(rec_id="entity_id"), on="rec_id", how="semi"))
        return bc0(cand, s1, pool, info)

    V.frames_test, V.build_context = frames_test, build_context
