"""v1.1 matcher retrained on the pruned pairs of ALL training queries (operating point `t03full`).

v1.1 t03 (src/baseline_v11.py) trains stage 1 + stage 2 on the pruned pairs of v1's 400K training queries
(1.83M rows).  This module keeps EVERYTHING of v1.1 (blocking union, blocking-time context, cross-fitted pruner,
keep rule t03 = top-1 always, pp >= 0.03, cap 10, the 72 stage-1 features, stage-2 features, two-tau policy) and
only changes the matcher's TRAINING SET: the pruned pairs of all 1,765,449 training queries (folds 1-4, role train)
of the three universes, i.e. about 4.4x more rows.

Protocol (unchanged from v1.1): nothing is fit on fold 0.  For a training query of fold k the keep rule uses the
OUT-OF-FOLD pruner probability (data_cache/v1/p/pruner_fold{k}.txt, trained by baseline_v11 --stages prune on the
400K training rows of folds != k), so the training rows of stage 1 are pruned the way val / test rows are pruned by
the full pruner.  Stage 1: full model on folds 1-4 (early stop on 5% held-out training queries) scores fold 0 and test;
4 fold models (trained on training folds != k at the best round count) score fold k -> stage-2 training inputs.
Stage 2 (A3 full_num_lr04) on the pruned OOF rows with p >= 0.001.  Thresholds: two-tau per country tuned on the full
fold 0 + held-out half check (baseline_v11.stage_evaluate).

Stages (python -m src.baseline_v12full --stages ...):
  repro_t03      harness check: the evaluation of op t03's own files reproduces 05b's t03 numbers exactly
                 (mix 0.98407 / US 0.98697 / India 0.98170), load_val_rows + t03's stage-1 model reproduces t03's val
                 p, and this module's per-universe stage-2 feature path reproduces t03's s2_val rows and p2.
  train_rows     kept-pair feature table of ALL training queries: data_cache/v1/p/op_t03full/train_rows_<U>.parquet
                 (same columns as data_cache/v1/p/rows_<U>.parquet).  Production path (build_context over the
                 union -> cheap flags -> OOF pruner -> keep rule -> featurize kept pairs).  The cached rows of v1's
                 400K queries are recomputed too and must be bit-identical (every cell, every pair) to
                 rows_<U>.parquet; only then are they reused (gate; V12_ALLOW_MISMATCH=1 = use the recomputed rows).
  train_s1       stage 1 + 4 OOF fold models on the full table; val predictions (valpred.parquet, oof.parquet)
  s2             stage-2 features (train: OOF p, val: full-model p) + stage-2 model + s2pred_val.parquet
  evaluate       baseline_v11.stage_evaluate(op) + deltas vs t03
  checks         baseline_v11.stage_checks(op) + loss buckets vs t03
  tune           light LightGBM tuning of stage 1 on the training folds only: train on folds 1-3 (early stop on 5%
                 of their queries), score fold 4 (out-of-fold) -> log-loss / AUC per config.  Fold 0 is not used.
  (retrain)      = --variant <config> --stages train_s1,s2,evaluate: stage 1 with TUNE_GRID[config], models in
                 data_cache/v1/p/op_t03full_<config>/ (training rows shared with op_t03full)
  bag            3-seed bag of stage 1 (full models seeds 0,1,2; stage 2 unchanged) -> val delta
  predict_test   baseline_v11.stage_predict_test(op, blocking='cached') for the countries without a prediction file;
                 kept pairs must equal op_t03's AND output_v11/candidate_pairs.tsv exactly.  V12_USE_BAG=1: stage-1 bag,
                 predictions in <op dir>/bag/.
  build_file     t03full thresholds + one-owner (src/france/make_variant.py, as B0) for US and India on top of
                 upload_queue/1_B0 (-> upload_queue/9_FULL<sfx>) and on top of upload_queue/4_B1 (-> 9_FULL_B1<sfx>),
                 <sfx> = _<variant> and/or _bag (base op: none); France rows byte-identical to the base; official
                 validator with the candidate file; subset + row checks.  An existing staged file with different
                 content is never overwritten without --force.

Options: --smoke [--max-queries N] = small end-to-end run (train_rows on US_A with N sampled training queries, capped
rounds, evaluate/checks on the full val fold 0) into the scratch dir V12_SCRATCH; --force = redo finished work;
--variant NAME = stage-1 config TUNE_GRID[NAME].

Extra pair-feature hook (for a later run combining t03full with the cross-encoder score `ce`):
  V12_EXTRA=path1.parquet[,path2.parquet]   parquet files with columns s1_id, rec_id, <feature>...; every non-key
  column is appended to the stage-1 (and stage-2) feature list and joined by (s1_id, rec_id) into the training, val
  and test rows (see `configure_extras` / `attach_extra`).  Pairs without a row get NaN.  Not used in this run.
  Use it with a --variant name (e.g. --variant ce) so that the base op_t03full models are not overwritten.

Log: eda_outputs/08_full.log (one line per run).  Numbers: eda_outputs/08_full_results.json; baseline_v11's own
results writes (ops.<op>.eval / checks, test.<op>.info) go to eda_outputs/08_full_v11res.json (seeded with 05b's
ops.t03) instead of 05b_results.json, which a concurrent job also rewrites.  Every read-modify-write of these two
json files takes a lock file and replaces the file atomically (several runs of this module may share them).
Threads: V11_THREADS (default 12).
"""
from __future__ import annotations

import os

N_THREADS = int(os.environ.get("V11_THREADS", "12"))
for _v in ("V11_THREADS", "V1B_THREADS", "V1_THREADS", "S2_THREADS", "BV0_THREADS", "POLARS_MAX_THREADS",
           "OMP_NUM_THREADS", "BLOCKING_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.baseline_v11 as V11  # noqa: E402  (imported, never edited)
import src.baseline_v1 as V  # noqa: E402
from src.scorer import per_entity_f05  # noqa: E402,F401
from src.split import load_split, truth_pairs  # noqa: E402
from src.v1 import features as XF  # noqa: E402
from src.v1 import pruner as PR  # noqa: E402
from src.v1 import run_stage2 as RS  # noqa: E402
from src.v1 import stage2 as S2  # noqa: E402

B0 = V.B0
CACHE, OUT = V.CACHE, V.OUT
P = V11.P
BASE_OP = "t03"
THR, CAP = 0.03, PR.CAP
assert V11.OPS[BASE_OP] == THR and CAP == 10
UNIVERSES = V.UNIVERSES
MIX = V.MIX
L2_FEATS, L3_FEATS, T1Q_SRC, DIAG = list(V.L2_FEATS), list(V.L3_FEATS), V.T1Q_SRC, V.DIAG
P_FLOOR = V.P_FLOOR
say, now = V.say, V.now


def rel(p: Path) -> str:
    try:
        return V.rel(Path(p))
    except ValueError:          # scratch paths (smoke runs) are outside the project
        return str(p)


SCRATCH = Path(os.environ.get("V12_SCRATCH", str(ROOT / "data_cache" / "v12" / "full" / "tmp")))
B0_FILE = ROOT / "upload_queue" / "1_B0" / "matching_results.tsv"
B1_FILE = ROOT / "upload_queue" / "4_B1" / "matching_results.tsv"
CAND_FILE = ROOT / "output_v11" / "candidate_pairs.tsv"
SR = ROOT / "6ab10eb3b23ba_student_resource" / "student_resource"
STAGED = {"B0": ROOT / "upload_queue" / "9_FULL", "B1": ROOT / "upload_queue" / "9_FULL_B1"}
BASES = {"B0": B0_FILE, "B1": B1_FILE}

# stage-1 LightGBM: v0/v1 parameters (baseline_v0.LGB_PARAMS) are the base; the tuning grid varies one factor at a time
TUNE_GRID = {
    "base": {},
    "leaves255": dict(num_leaves=255),
    "lr004": dict(learning_rate=0.04),
    "mdl50": dict(min_data_in_leaf=50),
    "ff10": dict(feature_fraction=1.0),
}

# ---- run configuration (set by configure(); module defaults = the full, base run) -----------------------------------
OP = "t03full"                 # op name of the models / val predictions (t03full, t03full_<variant>, t03full_smoke)
D = P / "op_t03full"           # model + val-prediction dir of OP
DR = P / "op_t03full"          # training-row dir (shared by the base op and its variants)
V12 = CACHE / "v12" / "full"   # build dir of the submission files
LOG = OUT / "08_full.log"
RES = OUT / "08_full_results.json"
V11RES = OUT / "08_full_v11res.json"
MAX_ROUNDS = 8000
S2_MAX_ROUNDS = 8000
S1_PARAMS_EXTRA: dict = {}
SMOKE = False
MAX_Q = 0
FORCE = False
USE_BAG = os.environ.get("V12_USE_BAG", "0") == "1"
_OPDIRS: dict[str, Path] = {}


def configure(smoke: bool = False, max_queries: int = 0, variant: str = "", force: bool = False):
    global OP, D, DR, V12, RES, V11RES, MAX_ROUNDS, S2_MAX_ROUNDS, S1_PARAMS_EXTRA, SMOKE, MAX_Q, FORCE, STAGED
    SMOKE, MAX_Q, FORCE = smoke, max_queries, force
    S1_PARAMS_EXTRA = dict(json.loads(os.environ.get("V12_S1_PARAMS", "{}")))
    if variant:
        S1_PARAMS_EXTRA.update(TUNE_GRID.get(variant, {}))   # a non-grid tag (e.g. 'ce') keeps the base params
    if smoke:
        OP = "t03full_smoke" + (f"_{variant}" if variant else "")
        D = DR = SCRATCH / f"op_{OP}"
        V12 = SCRATCH / "v12"
        RES = SCRATCH / "08_full_results_smoke.json"
        V11RES = SCRATCH / "08_full_v11res_smoke.json"
        MAX_ROUNDS = S2_MAX_ROUNDS = 300
        STAGED = {b: SCRATCH / f"staged_{b}" for b in BASES}
        SCRATCH.mkdir(parents=True, exist_ok=True)
        V11.OUT = SCRATCH                      # baseline_v11's per-op csv files of the smoke run
        for f in ("04d_error_types.csv", "05b_error_types_t03.csv"):
            shutil.copyfile(OUT / f, SCRATCH / f)
    else:
        OP = "t03full" + (f"_{variant}" if variant else "")
        D, DR = P / f"op_{OP}", P / "op_t03full"
        sfx = (f"_{variant}" if variant else "") + ("_bag" if USE_BAG else "")
        V12 = CACHE / "v12" / f"full{sfx}"
        STAGED = {"B0": ROOT / "upload_queue" / f"9_FULL{sfx}", "B1": ROOT / "upload_queue" / f"9_FULL_B1{sfx}"}
    for d in (D, DR):
        d.mkdir(parents=True, exist_ok=True)
    V11.OPS[OP] = THR                          # registers the op with baseline_v11 (load_op_rows, stage_evaluate, ...)
    _OPDIRS[OP] = D
    V11.RES = V11RES                           # baseline_v11's res_set/load_res -> private json (see docstring)
    def _seed(r):
        if BASE_OP not in r.get("ops", {}):
            src = json.loads((OUT / "05b_results.json").read_text())
            r.setdefault("note", "baseline_v11 results of src/baseline_v12full runs; ops.t03 copied from "
                                 "05b_results.json")
            r.setdefault("ops", {})[BASE_OP] = src["ops"][BASE_OP]
    json_update(V11RES, _seed)
    say(f"configure: OP={OP} D={D} DR={DR} smoke={SMOKE} max_q={MAX_Q} s1_params_extra={S1_PARAMS_EXTRA} "
        f"threads={N_THREADS} use_bag={USE_BAG}")


_OP_DIR0 = V11.op_dir


def _op_dir(op: str) -> Path:
    if op in _OPDIRS:
        _OPDIRS[op].mkdir(parents=True, exist_ok=True)
        return _OPDIRS[op]
    return _OP_DIR0(op)


V11.op_dir = _op_dir


def out_file(name: str) -> Path:
    return (SCRATCH if SMOKE else OUT) / name


# ---------------------------------------------------------------------------------------------------------------------
# logging (one line per run in eda_outputs/08_full.log) + results json
# ---------------------------------------------------------------------------------------------------------------------
class _Lock:
    """Cross-process lock (O_EXCL lock file) around every read-modify-write of a results json: several processes of
    this module (e.g. a --variant run next to the base run) share 08_full_results.json / 08_full_v11res.json."""

    def __init__(self, path: Path):
        self.lock = path.with_name(path.name + ".lock")

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(str(self.lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except (FileExistsError, PermissionError):
                if time.time() - t0 > 60:          # stale lock of a killed process
                    try:
                        os.remove(str(self.lock))
                    except OSError:
                        pass
                    t0 = time.time()
                time.sleep(0.05)

    def __exit__(self, *a):
        os.close(self.fd)
        for _ in range(100):
            try:
                os.remove(str(self.lock))
                break
            except PermissionError:
                time.sleep(0.05)
        return False


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _write_json(path: Path, r: dict):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(r, indent=1, default=float))
    for _ in range(200):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                    # a reader without the lock (older code) holds the file
            time.sleep(0.05)
    os.replace(tmp, path)


def json_get(path: Path) -> dict:
    with _Lock(path):
        return _read_json(path)


def json_update(path: Path, fn):
    """fn(dict) mutates the freshly re-read json in place; written back atomically, under the lock."""
    with _Lock(path):
        r = _read_json(path)
        fn(r)
        _write_json(path, r)


def json_set(path: Path, keys: list[str], value):
    def f(r):
        d = r
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
    json_update(path, f)


def load_res() -> dict:
    return json_get(RES)


def res_set(path: list[str], value):
    json_set(RES, path, value)


# baseline_v11's own result helpers -> the same locked, atomic path on V11.RES (= V11RES after configure)
V11.load_res = lambda: json_get(V11.RES)
V11.res_set = lambda path, value: json_set(V11.RES, path, value)
V11.save_res = lambda upd: json_update(V11.RES, lambda r: r.update(upd))


def res_get(path: list[str], default=None):
    d = load_res()
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


class Run:
    """start | end | seconds | command :: what | OK/FAILED | key numbers | out | peak RSS"""

    def __init__(self, what: str):
        self.what, self.nums, self.outs = ("[smoke] " if SMOKE else "") + what, {}, []

    def __enter__(self):
        V.MEM.start()
        V.MEM.reset()
        self.start, self.t0 = now(), time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        self.sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        cmd = "python -m src.baseline_v12full " + " ".join(sys.argv[1:])
        line = (f"{self.start} | {now()} | {self.sec:.0f}s | {cmd} :: {self.what} | {status} | {nums} | "
                f"out: {', '.join(self.outs) if self.outs else '-'} | peak_rss {V.MEM.run_peak:.1f}G\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status, f"{self.sec:.0f}s", f"peak {V.MEM.run_peak:.1f}G")
        res_set(["timings", self.what[:110]], dict(sec=round(self.sec, 1), peak_rss_gb=round(V.MEM.run_peak, 2),
                                                   status=status, nums={k: v for k, v in self.nums.items()}))
        return False


V11.Run = Run          # every baseline_v11 stage reused below logs to 08_full.log / 08_full_results.json


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def split_meta() -> pl.DataFrame:
    return load_split().select("s1_id", "universe", "country", "sub", "t", "fold")


def _save_model(m, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    m.save_model(str(tmp))
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------------------------------
# extra pair-feature hook (documented in the module docstring; not used in this run)
# ---------------------------------------------------------------------------------------------------------------------
EXTRA_FEATS: list[str] = []
_EXTRA: pl.DataFrame | None = None


def configure_extras(paths: list[str]):
    """Load extra pair features (parquet: s1_id, rec_id, <feat>...) and extend the stage-1 / stage-2 feature lists.
    Must be called before any training / scoring stage; `attach_extra` joins them into every row table."""
    global _EXTRA, EXTRA_FEATS
    if not paths:
        return
    frames = [pl.read_parquet(p) for p in paths]
    x = frames[0]
    for f in frames[1:]:
        x = x.join(f, on=["s1_id", "rec_id"], how="full", coalesce=True)
    EXTRA_FEATS = [c for c in x.columns if c not in ("s1_id", "rec_id")]
    _EXTRA = x.unique(["s1_id", "rec_id"])
    L2_FEATS.extend(EXTRA_FEATS)
    L3_FEATS.extend(EXTRA_FEATS)
    V11.L2_FEATS, V11.L3_FEATS = L2_FEATS, L3_FEATS          # score_kept (test path) reads baseline_v11's globals
    _feat0 = V.featurize

    def featurize_with_extra(cc, s1, pool, xs1, xpool):
        return attach_extra(_feat0(cc, s1, pool, xs1, xpool))

    V.featurize = featurize_with_extra
    say(f"extras: {EXTRA_FEATS} from {paths} ({_EXTRA.height:,} pairs)")


def attach_extra(df: pl.DataFrame) -> pl.DataFrame:
    if _EXTRA is None:
        return df
    return df.join(_EXTRA.select(["s1_id", "rec_id"] + [c for c in EXTRA_FEATS if c not in df.columns]),
                   on=["s1_id", "rec_id"], how="left", maintain_order="left")


# ---------------------------------------------------------------------------------------------------------------------
# row comparison (bit identity)
# ---------------------------------------------------------------------------------------------------------------------
def _compare_rows(a: pl.DataFrame, b: pl.DataFrame, cols: list[str]) -> dict:
    """a, b joined on (s1_id, rec_id): per-column count of differing cells (null-aware, NaN == NaN), + dtype diffs.
    Float cells are compared as exact values (== on the stored float), i.e. bit identity up to NaN payloads / -0.0."""
    j = a.join(b, on=["s1_id", "rec_id"], how="inner", suffix="_b")
    out = {"pairs_only_recomputed": a.join(b, on=["s1_id", "rec_id"], how="anti").height,
           "pairs_only_cached": b.join(a, on=["s1_id", "rec_id"], how="anti").height, "pairs_common": j.height,
           "dup_pairs_recomputed": a.height - a.select("s1_id", "rec_id").unique().height,
           "dup_pairs_cached": b.height - b.select("s1_id", "rec_id").unique().height}
    mism = {}
    for c in cols:
        if c in ("s1_id", "rec_id"):
            continue
        if c not in a.columns or c not in b.columns:
            mism[c] = "missing column"
            continue
        x, y = j[c], j[f"{c}_b"]
        if x.dtype != y.dtype:
            mism[c] = f"dtype {x.dtype} vs {y.dtype}"
            continue
        if x.dtype.is_float():
            xn, yn = x.fill_nan(None), y.fill_nan(None)
        else:
            xn, yn = x, y
        d = int(((xn != yn).fill_null(False) | (xn.is_null() != yn.is_null())).sum())
        if d:
            mism[c] = d
    out["cols_with_mismatch"] = mism
    out["cells_mismatched"] = sum(v for v in mism.values() if isinstance(v, int))
    out["identical"] = (out["pairs_only_cached"] == 0 and out["pairs_only_recomputed"] == 0
                        and out["dup_pairs_recomputed"] == 0 and out["dup_pairs_cached"] == 0 and not mism)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# step 1: kept-pair feature table of ALL training queries (production path with the OOF pruner)
# ---------------------------------------------------------------------------------------------------------------------
def ref_cols() -> list[str]:
    return pl.read_parquet(P / "rows_US_A.parquet", n_rows=1).columns


def stage_train_rows(universes=UNIVERSES):
    cols = ref_cols()
    _, fold_models = PR.load_models(P)          # data_cache/v1/p/pruner_fold{1-4}.txt (baseline_v11 stage_prune)
    spl = load_split()
    for U in universes:
        path = DR / f"train_rows_{U}.parquet"
        if path.exists() and res_get(["train_rows", U]) is not None and not FORCE:
            say(f"train_rows {U}: done already ({rel(path) if not SMOKE else path})")
            continue
        with Run(f"train_rows {U}: build_context over the full union -> cheap flags -> OOF pruner (fold model k for "
                 f"fold k) -> keep t03 -> featurize kept pairs of " +
                 (f"{MAX_Q} sampled" if MAX_Q else "ALL") + " training queries (folds 1-4); rows of v1's 400K queries "
                 "must be bit-identical to rows_<U> (gate)") as r:
            tm = {}
            t0 = time.time()
            s1, pool = V.frames_train(U)
            s1 = PR.attach_keys(s1, "train", ("s1",))
            pool = PR.attach_keys(pool, "train", ("s2", "s3"))
            cand = pl.read_parquet(V.V1 / f"cand_{U}.parquet")
            r.nums["union_pairs"] = cand.height
            c = V.build_context(cand, s1, pool)          # over ALL queries of U (keeps fold, y)
            del cand
            gc.collect()
            tm["context_s"] = round(time.time() - t0, 1)
            c = c.filter(pl.col("fold") >= 1)
            tr_ids = spl.filter((pl.col("universe") == U) & (pl.col("role") == "train")).select("s1_id").sort("s1_id")
            if MAX_Q:
                tr_ids = tr_ids.sample(min(MAX_Q, tr_ids.height), seed=0)
            qsel = (s1.select(pl.col("q").cast(pl.Int32), pl.col("entity_id").alias("s1_id"))
                    .join(tr_ids, on="s1_id", how="semi").select("q"))
            if MAX_Q:
                c = c.join(qsel, on="q", how="semi")
            r.nums["train_union_pairs"] = c.height
            r.nums["train_queries_total"] = qsel.height
            r.nums["train_queries_with_union_pairs"] = c["q"].n_unique()
            assert c.join(qsel, on="q", how="anti").height == 0, "a fold>=1 union pair of a non-training query"
            t0 = time.time()
            codes = PR.encode(s1, pool)
            kept = []
            for k in (1, 2, 3, 4):
                ck = c.filter(pl.col("fold") == k)
                qi, ri = ck["q"].to_numpy().astype(np.int64), ck["r"].to_numpy().astype(np.int64)
                eq = PR.eq_features(qi, ri, codes, [f for f in V11.PRUNER_FEATS if f in PR.ALL_EQ])
                X = PR.matrix(ck, eq, V11.PRUNER_FEATS)
                pp = PR.predict(fold_models[k], X)       # OOF: pruner model k never saw fold k
                del X, eq, qi, ri
                rid = pool["entity_id"].gather(ck["r"])
                rk = PR.rank_in_query(pl.DataFrame({"q": ck["q"], "pp": pp, "rec_id": rid}), qcol="q")
                n_union = ck.height
                ck = ck.with_columns(pp=pl.Series(pp), rk_pp=rk).filter(PR.keep_expr(THR, CAP))
                kept.append(ck)
                r.nums[f"f{k}_union"] = n_union
                r.nums[f"f{k}_kept"] = ck.height
                say(f"  {U} fold {k}: {n_union:,} union pairs -> kept {ck.height:,}")
                del ck, pp, rk, rid
                gc.collect()
            del c, codes
            gc.collect()
            kc = pl.concat(kept).sort("q", "r")
            del kept
            tm["prune_s"] = round(time.time() - t0, 1)
            nq = kc["q"].n_unique()
            assert nq == r.nums["train_queries_with_union_pairs"], "a training query lost all its pairs (top-1 rule)"
            r.nums.update(train_queries=nq, kept_pairs=kc.height, kept_per_query=kc.height / nq,
                          pos_rate=float(kc["y"].cast(pl.Float64).mean()), pos=int(kc["y"].sum()))
            t0 = time.time()
            xs1, xpool = XF.prepare(*XF.load_universe_frames(U))
            tm["entity_prep_s"] = round(time.time() - t0, 1)
            t0 = time.time()
            rows = []
            for i, cc in enumerate(V.query_chunks(kc, 60_000)):
                F = V.featurize(cc, s1, pool, xs1, xpool)
                rows.append(F.select(cols))
                if i % 5 == 0:
                    say(f"  {U} featurized chunk {i}: {F.height:,} pairs")
                del F
                gc.collect()
            rows = pl.concat(rows)
            tm["pair_features_s"] = round(time.time() - t0, 1)
            del kc, xs1, xpool, s1, pool
            gc.collect()
            # bit-identity vs the cached rows of v1's 400K training queries (rows_<U>: loosest op -> filter t03)
            cached = pl.read_parquet(P / f"rows_{U}.parquet").filter((pl.col("fold") >= 1) & PR.keep_expr(THR, CAP))
            if MAX_Q:
                cached = cached.join(tr_ids, on="s1_id", how="semi")
            cq = cached.select("s1_id").unique()
            rec = rows.join(cq, on="s1_id", how="semi")
            cmp = _compare_rows(rec, cached, cols)
            cmp.update(cached_queries=cq.height, cached_rows=cached.height)
            say(f"  {U} cached-vs-recomputed: {cmp}")
            r.nums.update(cached_queries=cq.height, cached_rows=cached.height, cached_only=cmp["pairs_only_cached"],
                          recomputed_only=cmp["pairs_only_recomputed"], cells_mismatched=cmp["cells_mismatched"],
                          bit_identical=cmp["identical"])
            if cmp["identical"]:
                # gate passed: cached rows (as v1.1 trained on them) for the 400K queries + recomputed rows for the rest
                new = rows.join(cq, on="s1_id", how="anti")
                final = pl.concat([cached.select(cols), new.select(cols)], how="vertical").sort("s1_id", "rec_id")
                src = "cached rows for v1's 400K queries (bit-identical), recomputed rows for the others"
            elif os.environ.get("V12_ALLOW_MISMATCH", "0") == "1":
                new = rows
                final = rows.sort("s1_id", "rec_id")
                src = "recomputed rows for every query (cached rows NOT identical; V12_ALLOW_MISMATCH=1)"
            else:
                res_set(["train_rows_failed", U], cmp)
                raise AssertionError(f"{U}: recomputed rows differ from the cached rows_{U}: {cmp}")
            assert final.select("s1_id", "rec_id").unique().height == final.height
            final.write_parquet(path)
            r.nums.update(rows=final.height, rows_from_cache=final.height - new.height, rows_new=new.height, **tm)
            r.outs.append(rel(path) if not SMOKE else str(path))
            res_set(["train_rows", U], dict(r.nums, compare=cmp, source=src))
            del rows, rec, cached, new, final
            gc.collect()
    tot = load_res()["train_rows"]
    us = [U for U in UNIVERSES if U in tot]
    summ = {"universes": us, "rows": sum(tot[U]["rows"] for U in us),
            "queries": sum(tot[U]["train_queries"] for U in us),
            "pos_rate": sum(tot[U]["rows"] * tot[U]["pos_rate"] for U in us) / sum(tot[U]["rows"] for U in us),
            "kept_per_query": sum(tot[U]["rows"] for U in us) / sum(tot[U]["train_queries"] for U in us),
            "bit_identical_all": all(tot[U]["bit_identical"] for U in us)}
    res_set(["train_rows", "summary"], summ)
    say("train_rows summary", summ)


# ---------------------------------------------------------------------------------------------------------------------
# row loaders
# ---------------------------------------------------------------------------------------------------------------------
def train_universes() -> list[str]:
    us = [U for U in UNIVERSES if (DR / f"train_rows_{U}.parquet").exists()]
    if not SMOKE:
        assert us == list(UNIVERSES), f"training rows missing: have {us}"
    return us


def load_train_rows(cols: list[str], folds=(1, 2, 3, 4)) -> pl.DataFrame:
    assert 0 not in folds
    cols = list(dict.fromkeys(["s1_id", "rec_id", "y", "fold"] + cols))
    out = [pl.scan_parquet(DR / f"train_rows_{U}.parquet").filter(pl.col("fold").is_in(list(folds)))
           .select([c for c in cols if c not in EXTRA_FEATS]).collect() for U in train_universes()]
    df = pl.concat(out, how="vertical_relaxed")
    assert int((df["fold"] == 0).sum()) == 0
    df = attach_extra(df)
    return df.join(split_meta().drop("fold"), on="s1_id", how="left", maintain_order="left")


def load_val_rows(cols: list[str]) -> pl.DataFrame:
    """Val fold 0 kept rows at t03 from the cached rows_<U> (identical to op t03's val rows)."""
    df = V11.load_op_rows(OP, "val", [c for c in cols if c not in EXTRA_FEATS])
    return attach_extra(df)


def _rows_for(keys: pl.DataFrame, cols: list[str], role: str) -> pl.DataFrame:
    cols = list(dict.fromkeys(["s1_id", "rec_id"] + [c for c in cols if c not in EXTRA_FEATS]))
    out = []
    for U in UNIVERSES:
        k = keys.filter(pl.col("universe") == U)
        if k.height == 0:
            continue
        src = DR / f"train_rows_{U}.parquet" if role == "train" else P / f"rows_{U}.parquet"
        x = pl.scan_parquet(src).select(cols).join(k.select("s1_id", "rec_id").lazy(), on=["s1_id", "rec_id"],
                                                    how="semi").collect()
        out.append(k.join(x, on=["s1_id", "rec_id"], how="left", maintain_order="left"))
    return attach_extra(pl.concat(out, how="vertical_relaxed"))


# ---------------------------------------------------------------------------------------------------------------------
# harness check: t03's own files reproduce t03's published numbers through this module's code paths
# ---------------------------------------------------------------------------------------------------------------------
def stage_repro_t03():
    import lightgbm as lgb
    ref = json.loads((OUT / "05b_results.json").read_text())["ops"][BASE_OP]["eval"]
    d03 = _OP_DIR0(BASE_OP)                     # read-only
    e = V.val_ents()
    truth = truth_pairs(e.select("s1_id"))
    with Run("repro_t03: (1) exact-scorer evaluation of op t03's files vs 05b ops.t03.eval; (2) load_val_rows + t03 "
             "s1_full.txt vs t03 valpred p; (3) this module's per-universe stage-2 features on t03 valpred vs t03 "
             "s2_val + t03 s2_model p2 vs t03 s2pred_val") as r:
        pairs = V11.op_scores(BASE_OP).join(e.select("s1_id"), on="s1_id", how="semi")
        out = RS.full_eval(pairs, "repro t03", truth, e, detail=False)
        dif = {c: out[c] - ref[c] for c in ("mix", "US", "India", "US_A", "US_B")}
        r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], max_absdiff_eval=max(abs(v) for v in
                                                                                             dif.values()),
                      tau_same=bool(list(out["tau_US"]) == list(ref["tau_US"]) and
                                    list(out["tau_India"]) == list(ref["tau_India"])))
        assert r.nums["max_absdiff_eval"] < 1e-12 and r.nums["tau_same"], (dif, out["tau_US"], out["tau_India"])
        assert round(out["mix"], 5) == 0.98407 and round(out["US"], 5) == 0.98697 and round(out["India"], 5) == 0.98170
        # (2) val rows + stage-1 model
        m1 = lgb.Booster(model_file=str(d03 / "s1_full.txt"))
        va = load_val_rows(V.L2_FEATS)
        pv = V.predict_np(m1, V.to_matrix(va, V.L2_FEATS))
        vp03 = pl.read_parquet(d03 / "valpred.parquet", columns=["s1_id", "rec_id", "p"])
        j = va.select("s1_id", "rec_id").with_columns(p_new=pl.Series(pv)).join(
            vp03, on=["s1_id", "rec_id"], how="full", coalesce=True)
        r.nums.update(val_rows=va.height, val_rows_t03=vp03.height, val_only_one=int(j["p"].is_null().sum() +
                                                                                    j["p_new"].is_null().sum()),
                      val_p_maxabs=float((j["p_new"] - j["p"]).abs().max()))
        del va, pv, j
        # (3) stage-2 features through s2_features_for (per universe) + t03's stage-2 model
        k = pl.read_parquet(d03 / "valpred.parquet")
        f = s2_features_for(k, "val")
        s2v = pl.read_parquet(d03 / "s2_val.parquet")
        cmp = _compare_rows(f.select(["s1_id", "rec_id"] + V.L3_FEATS), s2v.select(["s1_id", "rec_id"] + V.L3_FEATS),
                            V.L3_FEATS)
        m2 = lgb.Booster(model_file=str(d03 / "s2_model.txt"))
        p2 = V.predict_np(m2, V.to_matrix(f, V.L3_FEATS))
        s2p = pl.read_parquet(d03 / "s2pred_val.parquet", columns=["s1_id", "rec_id", "p2"])
        j = f.select("s1_id", "rec_id").with_columns(p2_new=pl.Series(p2)).join(s2p, on=["s1_id", "rec_id"],
                                                                                 how="full", coalesce=True)
        r.nums.update(s2_rows=f.height, s2_rows_t03=s2v.height, s2_identical=cmp["identical"],
                      s2_cells_mismatched=cmp["cells_mismatched"],
                      p2_only_one=int(j["p2"].is_null().sum() + j["p2_new"].is_null().sum()),
                      p2_maxabs=float((j["p2_new"] - j["p2"]).abs().max()))
        res_set(["repro_t03"], dict(r.nums, eval=dict((c, out[c]) for c in ("mix", "US", "India", "US_A", "US_B")),
                                    ref=dict((c, ref[c]) for c in ("mix", "US", "India", "US_A", "US_B")),
                                    s2_compare=cmp))
        assert r.nums["val_only_one"] == 0 and r.nums["val_p_maxabs"] < 1e-9, r.nums
        assert cmp["identical"] and r.nums["p2_only_one"] == 0 and r.nums["p2_maxabs"] < 1e-9, (cmp, r.nums)


# ---------------------------------------------------------------------------------------------------------------------
# step 2: stage 1 (+ OOF) on the full table, stage 2, evaluation
# ---------------------------------------------------------------------------------------------------------------------
def s1_params(extra: dict | None = None, seed: int = 0) -> dict:
    return V.lgb_params(**dict(S1_PARAMS_EXTRA, **(extra or {}), seed=seed))


def _fingerprint(params: dict, rows: int) -> dict:
    return {"params": {k: v for k, v in params.items() if k != "num_threads"}, "rows": rows,
            "max_rounds": MAX_ROUNDS}


def stage_train_s1(seed: int = 0, tag: str = ""):
    """tag '' = the op's models (s1_full.txt, s1_fold{k}.txt, oof.parquet, valpred.parquet); tag 'seedN' = bag member
    (full model + val predictions only).  Resumable model by model (s1_meta*.json fingerprints params + rows)."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    params = s1_params(seed=seed)
    sfx = f"_{tag}" if tag else ""
    fp_path = D / f"s1_meta{sfx}.json"
    done = (D / f"valpred{sfx}.parquet").exists() and (tag or (D / "oof.parquet").exists()) and fp_path.exists()
    if done and not FORCE and res_get(["ops", OP, f"stage1{sfx}"]) is not None:
        say(f"[{OP}{sfx}] stage-1: done already")
        return
    with Run(f"[{OP}{sfx}] stage-1: {len(L2_FEATS)} features, params {S1_PARAMS_EXTRA or 'v1 base'} seed {seed}, on "
             f"the PRUNED pairs of " + ("sampled" if SMOKE else "ALL") + f" training queries (thr {THR}, cap {CAP}; "
             f"OOF pruner), early stop on 5% held-out training queries" + ("" if tag else " + 4 OOF fold models")) as r:
        tr = load_train_rows(L2_FEATS)
        X = V.to_matrix(tr, L2_FEATS)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        r.nums.update(rows=X.shape[0], queries=tr["s1_id"].n_unique(), pos=int(y.sum()), pos_rate=float(y.mean()),
                      holdout_rows=int(ho.sum()), n_feats=len(L2_FEATS))
        say(f"X {X.shape} {X.nbytes / 1e9:.1f} GB")
        fp = _fingerprint(params, X.shape[0])
        meta = json.loads(fp_path.read_text()) if fp_path.exists() else {}
        reuse = (not FORCE) and meta.get("fp") == fp
        if not reuse:
            meta = {"fp": fp}
        full = lgb.Dataset(X, y, feature_name=L2_FEATS, free_raw_data=False, params=params).construct()
        t1 = time.time()
        if reuse and "best_iter" in meta and (D / f"s1_full{sfx}.txt").exists():
            m = lgb.Booster(model_file=str(D / f"s1_full{sfx}.txt"))
            best = meta["best_iter"]
            assert m.num_trees() == best, (m.num_trees(), best)
            say(f"[{OP}{sfx}] full model loaded (best_iter {best})")
        else:
            m = lgb.train(params, full.subset(np.flatnonzero(~ho).astype(np.int32)), MAX_ROUNDS,
                          valid_sets=[full.subset(np.flatnonzero(ho).astype(np.int32))],
                          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            best = m.best_iteration or MAX_ROUNDS
            es_ll = float(m.best_score["valid_0"]["binary_logloss"]) if m.best_score else None
            _save_model(m, D / f"s1_full{sfx}.txt")       # saves the best iteration
            m = lgb.Booster(model_file=str(D / f"s1_full{sfx}.txt"))
            meta.update(best_iter=best, train_s=round(time.time() - t1), holdout_logloss_es=es_ll)
            fp_path.write_text(json.dumps(meta, indent=1))
        r.nums.update(best_iter=best, full_train_s=meta.get("train_s"), holdout_logloss_es=meta.get("holdout_logloss_es"))
        r.outs.append(rel(D / f"s1_full{sfx}.txt") if not SMOKE else str(D / f"s1_full{sfx}.txt"))
        if not tag:
            pl.DataFrame({"feature": L2_FEATS, "gain": m.feature_importance("gain")}).with_columns(
                share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True).write_csv(
                out_file(f"05b_importance_s1_{OP}.csv"))
            # holdout log-loss of the saved (best-iteration) model on the 5% held-out training queries
            ph = np.clip(V.predict_np(m, X[ho]).astype(np.float64), 1e-7, 1 - 1e-7)
            r.nums["holdout_logloss"] = float(-np.mean(y[ho] * np.log(ph) + (1 - y[ho]) * np.log(1 - ph)))
            p = np.full(X.shape[0], np.nan, np.float32)
            for k in (1, 2, 3, 4):
                t1 = time.time()
                fk = D / f"s1_fold{k}.txt"
                if reuse and meta.get(f"fold{k}_done") and fk.exists():
                    mk = lgb.Booster(model_file=str(fk))
                    say(f"[{OP}] fold {k}: loaded")
                else:
                    mk = lgb.train(params, full.subset(np.flatnonzero(fold != k).astype(np.int32)), best)
                    _save_model(mk, fk)
                    meta[f"fold{k}_done"] = True
                    meta[f"fold{k}_s"] = round(time.time() - t1)
                    fp_path.write_text(json.dumps(meta, indent=1))
                te = fold == k
                p[te] = V.predict_np(mk, X[te])
                r.nums[f"oof_auc_f{k}"] = float(roc_auc_score(y[te], p[te]))
                say(f"[{OP}] fold {k}: {time.time() - t1:.0f}s auc {r.nums[f'oof_auc_f{k}']:.5f}")
                del mk
                gc.collect()
            assert not np.isnan(p).any()
            pe = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
            r.nums["oof_logloss"] = float(-np.mean(y * np.log(pe) + (1 - y) * np.log(1 - pe)))
            r.nums["oof_auc"] = float(roc_auc_score(y, p))
            tr.select("s1_id", "rec_id", "y", "fold", "universe", "country", "sub").with_columns(
                p=pl.Series(p)).write_parquet(D / "oof.parquet")
            r.outs += ["s1_fold{1-4}.txt", "oof.parquet"]
        del full, X, tr
        gc.collect()
        va = load_val_rows(L2_FEATS)
        pv = V.predict_np(m, V.to_matrix(va, L2_FEATS))
        va.select("s1_id", "rec_id", "y", "universe", "country", "sub", "t").with_columns(
            p=pl.Series(pv)).write_parquet(D / f"valpred{sfx}.parquet")        # Float64, as baseline_v11
        r.nums.update(val_rows=va.height, val_entities=va["s1_id"].n_unique(),
                      val_auc=float(roc_auc_score(va["y"].to_numpy(), pv)))
        r.outs.append(f"valpred{sfx}.parquet")
        res_set(["ops", OP, f"stage1{sfx}"], dict(r.nums, params={k: v for k, v in params.items()
                                                                   if k != "num_threads"}))


def s2_features_for(k: pl.DataFrame, role: str) -> pl.DataFrame:
    """k: s1_id, rec_id, y, universe, country, sub[, fold], p (stage-1 p of every kept pair) -> stage-2 feature rows
    for p >= P_FLOOR.  Per universe (bounded memory); s2_features is query-local, so this equals one call on all."""
    k = k.filter(pl.col("p") >= P_FLOOR).select([c for c in ("s1_id", "rec_id", "y", "universe", "country", "sub",
                                                             "fold", "p") if c in k.columns])
    out = []
    for U in UNIVERSES:
        ku = k.filter(pl.col("universe") == U)
        if ku.height == 0:
            continue
        x = _rows_for(ku, L2_FEATS + T1Q_SRC, role)
        recs = V.load_recs("train", x["rec_id"])
        f = S2.s2_features(V.s2_input(x), recs)
        out.append(f)
        say(f"  s2 features [{role}] {U}: {f.height:,} rows")
        del x, recs, f
        gc.collect()
    return pl.concat(out, how="vertical_relaxed")


def train_s2_lowmem(tr: pl.DataFrame, feats: list[str], seed: int = 0, max_rounds: int = 4000,
                    params: dict | None = None):
    """= run_stage2.train_s2 (same holdout, same datasets, same params, same refit) with float32 matrices built column
    by column instead of three float64 DataFrame.to_numpy copies (the table is ~4.4x v1.1's)."""
    import lightgbm as lgb
    params = dict(RS.LGB_PARAMS, seed=seed, **(params or {}))
    hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.10, seed=seed)
    ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
    X = V.to_matrix(tr, feats)
    y = tr["y"].to_numpy()
    da = lgb.Dataset(X[~ho], y[~ho], feature_name=feats)
    dh = lgb.Dataset(X[ho], y[ho], reference=da, feature_name=feats)
    m = lgb.train(params, da, max_rounds, valid_sets=[dh],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    best = m.best_iteration
    hl = float(m.best_score["valid_0"]["binary_logloss"])
    del da, dh, m
    gc.collect()
    dall = lgb.Dataset(X, y, feature_name=feats)
    m2 = lgb.train(params, dall, int(best * 1.1))
    return m2, best, hl


def stage_s2():
    import lightgbm as lgb
    for tag, src in (("train", "oof.parquet"), ("val", "valpred.parquet")):
        if (D / f"s2_{tag}.parquet").exists() and res_get(["ops", OP, f"s2feat_{tag}"]) is not None and not FORCE:
            say(f"[{OP}] stage-2 features [{tag}]: done already")
            continue
        with Run(f"[{OP}] stage-2 features [{tag}]: stage-1 p ({'OOF' if tag == 'train' else 'full model'}) >= "
                 f"{P_FLOOR} among the kept pairs") as r:
            k = pl.read_parquet(D / src)
            n0, pos0 = k.height, int(k["y"].sum())
            f = s2_features_for(k, tag)
            f.write_parquet(D / f"s2_{tag}.parquet")
            r.nums.update(rows_in=n0, rows_rescored=f.height, pos_in=pos0, pos_rescored=int(f["y"].sum()))
            r.outs.append(f"s2_{tag}.parquet")
            res_set(["ops", OP, f"s2feat_{tag}"], dict(r.nums))
            del f, k
            gc.collect()
    if (D / "s2_model.txt").exists() and (D / "s2pred_val.parquet").exists() and not FORCE and \
            res_get(["ops", OP, "stage2"]) is not None:
        say(f"[{OP}] stage-2 train: done already")
        return
    with Run(f"[{OP}] stage-2 train: {len(L3_FEATS)} features, lr 0.04, early stop on 10% held-out training "
             f"queries, refit on all at 1.1x") as r:
        tr = pl.read_parquet(D / "s2_train.parquet", columns=list(dict.fromkeys(["s1_id", "y"] + L3_FEATS)))
        t1 = time.time()
        m, best, hl = train_s2_lowmem(tr, L3_FEATS, params={"learning_rate": 0.04, "num_threads": N_THREADS},
                                      max_rounds=S2_MAX_ROUNDS)
        _save_model(m, D / "s2_model.txt")
        r.nums.update(rows=tr.height, pos=int(tr["y"].sum()), best_iter=best, trees=m.num_trees(),
                      holdout_logloss=hl, train_s=round(time.time() - t1))
        del tr
        gc.collect()
        va = pl.read_parquet(D / "s2_val.parquet")
        m = lgb.Booster(model_file=str(D / "s2_model.txt"))
        p2 = V.predict_np(m, V.to_matrix(va, L3_FEATS))
        va.select("s1_id", "rec_id", "y", "universe", "country", "sub", p1="p").with_columns(
            p2=pl.Series(p2)).write_parquet(D / "s2pred_val.parquet")
        r.outs += ["s2_model.txt", "s2pred_val.parquet"]
        res_set(["ops", OP, "stage2"], dict(r.nums))


def stage_evaluate():
    V11.stage_evaluate(OP)                      # -> 08_full_v11res.json[ops.<op>.eval], 05b_*_<op>.csv
    ev = V11.load_res()["ops"][OP]["eval"]
    t03 = V11.load_res()["ops"][BASE_OP]["eval"]
    d = {c: ev[c] - t03[c] for c in ("mix", "US", "India", "US_A", "US_B")}
    for h in ("applied_sub23", "tuned_sub01", "retuned_sub23"):
        d[f"heldout_{h}_mix"] = ev["heldout"][h]["mix"] - t03["heldout"][h]["mix"]
    d["stage1_only_mix"] = ev["stage1_only"]["mix"] - t03["stage1_only"]["mix"]
    res_set(["ops", OP, "eval"], {k: ev[k] for k in ("mix", "US", "India", "US_A", "US_B", "tau_US", "tau_India",
                                                     "pooled", "heldout", "ceiling", "cands_per_s1", "stage1_only")})
    res_set(["ops", OP, "eval_delta_vs_t03"], d)
    say(f"{OP} vs t03:", {k: round(v, 5) for k, v in d.items()})


def stage_checks():
    V11.stage_checks(OP)
    with Run(f"[{OP}] loss buckets vs t03 (05b_error_types_<op>.csv: committed-extension, gate, singleton FP, "
             f"no-true-candidate)") as r:
        a = pl.read_csv(OUT / "05b_error_types_t03.csv")
        b = pl.read_csv(V11.OUT / f"05b_error_types_{OP}.csv")
        bk = (a.select("country", "kind", n_t03="n", pts_t03="lost_points")
              .join(b.select("country", "kind", n_full="n", pts_full="lost_points"), on=["country", "kind"],
                    how="full", coalesce=True).with_columns(d_pts=pl.col("pts_full") - pl.col("pts_t03"))
              .sort("country", "kind"))
        bk.write_csv(out_file(f"08_full_loss_buckets_vs_t03_{OP}.csv"))
        res_set(["ops", OP, "loss_buckets_vs_t03"], bk.to_dicts())
        r.outs.append(f"08_full_loss_buckets_vs_t03_{OP}.csv")
        for row in bk.to_dicts():
            r.nums[f"{row['country']}_{row['kind'][:24]}"] = round(row["d_pts"], 4) if row["d_pts"] is not None \
                else None


# ---------------------------------------------------------------------------------------------------------------------
# step 3: light tuning (training folds only) + bag
# ---------------------------------------------------------------------------------------------------------------------
def stage_tune(configs=None):
    import lightgbm as lgb
    from sklearn.metrics import log_loss, roc_auc_score
    configs = configs or list(TUNE_GRID)
    with Run(f"[{OP}] stage-1 tuning on training folds only: train on folds 1-3 (early stop on 5% of their queries), "
             f"score fold 4 OOF; configs {configs}") as r:
        tr = load_train_rows(L2_FEATS)
        X = V.to_matrix(tr, L2_FEATS)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        assert (fold >= 1).all()
        fit = fold != 4
        hold = tr.filter(pl.col("fold") != 4).select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy() & fit
        del tr
        gc.collect()
        te = fold == 4
        ds = lgb.Dataset(X, y, feature_name=L2_FEATS, free_raw_data=False, params=s1_params()).construct()
        dtr = ds.subset(np.flatnonzero(fit & ~ho).astype(np.int32))
        dho = ds.subset(np.flatnonzero(ho).astype(np.int32))
        Xte, yte = X[te], y[te]
        rows = []
        prev = res_get(["tuning", "rows"], [])
        for name in configs:
            if any(x["config"] == name for x in prev) and not FORCE:
                rows.append([x for x in prev if x["config"] == name][0])
                say(f"  {name}: done already")
                continue
            params = V.lgb_params(**TUNE_GRID[name])
            t1 = time.time()
            m = lgb.train(params, dtr, MAX_ROUNDS, valid_sets=[dho],
                          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            best = m.best_iteration or MAX_ROUNDS
            p = V.predict_np(m, Xte)
            row = dict(config=name, params=TUNE_GRID[name], best_iter=best, train_s=round(time.time() - t1),
                       holdout_logloss=float(m.best_score["valid_0"]["binary_logloss"]),
                       oof4_logloss=float(log_loss(yte, np.clip(p, 1e-7, 1 - 1e-7))),
                       oof4_auc=float(roc_auc_score(yte, p)))
            rows.append(row)
            say(f"  {name}: {row}")
            r.nums[f"{name}_ll"] = row["oof4_logloss"]
            r.nums[f"{name}_auc"] = row["oof4_auc"]
            res_set(["tuning", "rows"], rows)
            del m, p
            gc.collect()
        best_cfg = min(rows, key=lambda x: x["oof4_logloss"])
        base = [x for x in rows if x["config"] == "base"]
        res_set(["tuning"], dict(rows=rows, best=best_cfg["config"], best_params=best_cfg["params"],
                                 gain_logloss_vs_base=(base[0]["oof4_logloss"] - best_cfg["oof4_logloss"]) if base
                                 else None,
                                 rule="fold-4 OOF log-loss (train folds 1-3); fold 0 never used",
                                 n_train_rows=int((fit & ~ho).sum()), n_holdout_rows=int(ho.sum()),
                                 n_oof4_rows=int(te.sum())))
        pl.DataFrame([{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in x.items()} for x in rows]
                     ).write_csv(out_file("08_full_tuning.csv"))
        r.outs.append("08_full_tuning.csv")
        r.nums["best"] = best_cfg["config"]


class _Bag:
    """Average of several boosters; quacks like a Booster for baseline_v1.predict_np / baseline_v11.score_kept."""

    def __init__(self, models):
        self.models = models

    def predict(self, X, num_threads=None):
        return np.mean([m.predict(X, num_threads=num_threads) for m in self.models], axis=0)


def bag_seeds() -> list[int]:
    return [int(s) for s in os.environ.get("V12_BAG_SEEDS", "0,1,2").split(",")]


def stage_bag():
    """3-seed bag of the op's stage-1 config: full models with seeds 0 (= s1_full.txt), 1, 2; val p averaged; the
    stage-2 model is unchanged (trained on the single-seed OOF p) and its val features are recomputed from the bagged
    p.  Reports the val delta of the bag; does not replace the op's files (V12_USE_BAG=1 for predict_test/build_file)."""
    import lightgbm as lgb
    seeds = bag_seeds()
    for s in seeds:
        if s != 0:
            stage_train_s1(seed=s, tag=f"seed{s}")
    e = V.val_ents()
    truth = truth_pairs(e.select("s1_id"))
    with Run(f"[{OP}] bag: average stage-1 val p over seeds {seeds}; stage-2 features from the bagged p; stage-2 "
             f"model unchanged; re-tuned two-tau + held-out half") as r:
        vps = [pl.read_parquet(D / ("valpred.parquet" if s == 0 else f"valpred_seed{s}.parquet")) for s in seeds]
        vp = vps[0].select("s1_id", "rec_id", "y", "universe", "country", "sub", "t")
        ps = [v.join(vp.select("s1_id", "rec_id"), on=["s1_id", "rec_id"], how="inner", maintain_order="right")["p"]
              .to_numpy() for v in vps]
        assert all(len(x) == vp.height for x in ps)
        vp = vp.with_columns(p=pl.Series(np.mean(ps, axis=0)))
        vp.write_parquet(D / "valpred_bag.parquet")
        f = s2_features_for(vp, "val")
        m2 = lgb.Booster(model_file=str(D / "s2_model.txt"))
        p2 = V.predict_np(m2, V.to_matrix(f, L3_FEATS))
        s2p = f.select("s1_id", "rec_id", "y", "universe", "country", "sub", p1="p").with_columns(p2=pl.Series(p2))
        s2p.write_parquet(D / "s2pred_val_bag.parquet")
        pairs = V.l3_scores(vp.select("s1_id", "rec_id", "y", "p"), s2p).join(e.select("s1_id"), on="s1_id", how="semi")
        out = RS.full_eval(pairs, f"v1.1 {OP} bag", truth, e, detail=False)
        out["heldout"] = RS.heldout_half(pairs, truth, f"v1.1 {OP} bag")
        ev = load_res()["ops"][OP]["eval"]
        out["delta_vs_single"] = {c: out[c] - ev[c] for c in ("mix", "US", "India")}
        out["delta_vs_single"]["heldout_applied_sub23_mix"] = (out["heldout"]["applied_sub23"]["mix"] -
                                                               ev["heldout"]["applied_sub23"]["mix"])
        out["seeds"] = seeds
        res_set(["ops", OP, "bag"], out)
        r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], d_mix=out["delta_vs_single"]["mix"],
                      d_heldout=out["delta_vs_single"]["heldout_applied_sub23_mix"], tau_US=str(out["tau_US"]),
                      tau_India=str(out["tau_India"]))
        r.outs += ["valpred_bag.parquet", "s2pred_val_bag.parquet"]


# ---------------------------------------------------------------------------------------------------------------------
# step 4: test scoring (cached blocking) + the US+India file on top of B0 / B1
# ---------------------------------------------------------------------------------------------------------------------
def test_op() -> str:
    """op name + dir of the test predictions: <op dir>/ (single stage-1 model) or <op dir>/bag/ (V12_USE_BAG=1)."""
    if not USE_BAG:
        return OP
    name = OP + "_bag"
    V11.OPS[name] = THR
    _OPDIRS[name] = D / "bag"
    return name


def _models_v12(op: str):
    """baseline_v11._models for this module: pruner_full + the op's stage-1 (optionally a seed bag) + stage-2 model,
    always read from D (the op's model dir), whatever the prediction dir."""
    import lightgbm as lgb
    pr = lgb.Booster(model_file=str(P / "pruner_full.txt"))
    m1 = lgb.Booster(model_file=str(D / "s1_full.txt"))
    m2 = lgb.Booster(model_file=str(D / "s2_model.txt"))
    if USE_BAG:
        ms = [m1] + [lgb.Booster(model_file=str(D / f"s1_full_seed{s}.txt")) for s in bag_seeds() if s != 0]
        say(f"test scoring with a {len(ms)}-model stage-1 bag")
        m1 = _Bag(ms)
    return pr, m1, m2


V11._models = _models_v12


def read_tsv_pairs(path: Path, col: str) -> pl.DataFrame:
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)   # empty cell -> null -> ""
    assert df.columns == ["source1_entity_id", col], df.columns
    return (df.with_columns(pl.col(col).fill_null("").str.split(",")).explode(col).filter(pl.col(col) != "")
            .select(s1_id="source1_entity_id", rec_id=col))


def stage_predict_test(countries=None):
    top = test_op()
    td = V11.op_dir(top)
    countries = countries or V11.test_countries()
    todo = [c for c in countries if FORCE or not (td / f"pred_test_{c}.parquet").exists()]
    if todo:
        V11.stage_predict_test(top, "cached", todo)   # -> <td>/pred_test_<ctry>.parquet
    with Run(f"[{top}] test kept pairs == op_t03 kept pairs == output_v11/candidate_pairs.tsv pairs") as r:
        cand = read_tsv_pairs(CAND_FILE, "candidate_entity_ids")
        mine = []
        for ctry in V11.test_countries():
            a = pl.read_parquet(td / f"pred_test_{ctry}.parquet", columns=["s1_id", "rec_id", "p"])
            b = pl.read_parquet(_OP_DIR0(BASE_OP) / f"pred_test_{ctry}.parquet", columns=["s1_id", "rec_id", "p"])
            j = a.join(b, on=["s1_id", "rec_id"], how="full", coalesce=True, suffix="_t03")
            r.nums[f"{ctry}_pairs"] = a.height
            r.nums[f"{ctry}_only_full"] = int(j["p_t03"].is_null().sum())
            r.nums[f"{ctry}_only_t03"] = int(j["p"].is_null().sum())
            r.nums[f"{ctry}_corr_p"] = float(np.corrcoef(j["p"].fill_null(0).to_numpy(),
                                                        j["p_t03"].fill_null(0).to_numpy())[0, 1])
            assert r.nums[f"{ctry}_only_full"] == 0 and r.nums[f"{ctry}_only_t03"] == 0, f"kept set differs for {ctry}"
            mine.append(a.select("s1_id", "rec_id"))
        mine = pl.concat(mine)
        r.nums.update(cand_file_pairs=cand.height, scored_pairs=mine.height,
                      only_in_cand_file=cand.join(mine, on=["s1_id", "rec_id"], how="anti").height,
                      only_scored=mine.join(cand, on=["s1_id", "rec_id"], how="anti").height,
                      dup_scored=mine.height - mine.unique().height)
        assert r.nums["only_in_cand_file"] == 0 and r.nums["only_scored"] == 0 and r.nums["dup_scored"] == 0 and \
            cand.height == mine.height, r.nums
        res_set(["test", top, "kept_pairs_check"], dict(r.nums))


def policy() -> dict:
    if USE_BAG:
        b = load_res()["ops"][OP]["bag"]
        return {"US": tuple(b["tau_US"]), "India": tuple(b["tau_India"])}
    return V11.op_policy(OP)


def _run_validator(matching: Path, cwd: Path) -> tuple[str, str]:
    cmd = [sys.executable, str(SR / "utils" / "validate_submission.py"), "--matching", str(matching), "--candidate",
           str(CAND_FILE), "--test-dir", str(SR / "dataset" / "test"), "--check-ids"]
    pr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(cwd),
                        env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    txt = (pr.stdout + "\n" + pr.stderr).strip()
    return ("PASS" if (pr.returncode == 0 and "PASS" in txt) else "FAIL"), txt


def _read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8", newline="") as f:
        data = f.read()
    assert "\r" not in data and data.endswith("\n")
    return data.split("\n")[:-1]


def stage_build_file():
    """US and India rows: <op> two-tau + one-owner via src/france/make_variant.py (exactly how B0 was built), on top of
    B0 (-> upload_queue/9_FULL) and on top of B1 (-> upload_queue/9_FULL_B1); France rows untouched."""
    import src.france.make_variant as MV
    pol = policy()
    td = V11.op_dir(test_op())
    V12.mkdir(parents=True, exist_ok=True)
    finals = {}
    for bname, bfile in BASES.items():
        base = bfile
        for ctry, sub in (("US", "US"), ("India", "IN")):
            out_dir = V12 / bname / f"step_{sub}"
            t = pol[ctry]
            with Run(f"[{OP}] make_variant --country {ctry} tau {t} --one-owner on top of {rel(base)} -> "
                     f"{rel(out_dir)}") as r:
                cmd = [sys.executable, "-m", "src.france.make_variant", "--base", str(base), "--out-dir", str(out_dir),
                       "--country", ctry, "--scores", str(td / f"pred_test_{ctry}.parquet"), "--score-col", "p",
                       "--tau1", str(t[0]), "--tau2", str(t[1]), "--one-owner", "--candidates", str(CAND_FILE),
                       "--label", f"FULL = {bname} with {ctry} rescored by {test_op()} (matcher trained on all "
                                  f"training queries)"]
                pr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    cwd=str(ROOT), env=dict(os.environ, PYTHONIOENCODING="utf-8"))
                say(pr.stdout[-3000:], pr.stderr[-2000:])
                r.nums["returncode"] = pr.returncode
                assert pr.returncode == 0, f"make_variant failed for {ctry} on {bname}"
                m = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
                r.nums.update(rows_changed=m["diff_vs_base"]["country_rows_changed"],
                              pairs_removed=m["diff_vs_base"]["pairs_removed"],
                              pairs_added=m["diff_vs_base"]["pairs_added"],
                              removed_by_one_owner=m.get("removed_by_one_owner"),
                              preds_per_s1=m["country_profile"]["preds_per_s1"],
                              share_empty=m["country_profile"]["share_empty"], validator=m["validator"])
                res_set(["file", test_op(), bname, "make_variant", ctry], {k: m[k] for k in (
                    "source", "diff_vs_base", "country_profile", "checks", "validator", "output_sha256")})
                base = out_dir / "matching_results.tsv"
                r.outs.append(rel(base))
        finals[bname] = base
    # independent checks of both files + staging
    s1 = pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "country", "row_idx"]).sort("row_idx")
    ctry_of = dict(zip(s1["entity_id"].to_list(), s1["country"].to_list()))
    cand = read_tsv_pairs(CAND_FILE, "candidate_entity_ids")
    # expected US/India rows recomputed from the scores (two-tau, deterministic ties, one-owner)
    exp = {}
    for ctry in ("US", "India"):
        sc = pl.read_parquet(td / f"pred_test_{ctry}.parquet", columns=["s1_id", "rec_id", "p"]).rename({"p": "score"})
        pred = MV.one_owner(MV.two_tau(sc, *pol[ctry]), sc)
        g = pred.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
        exp.update(dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list())))
    usin_rows = {}
    for bname, final in finals.items():
        with Run(f"[{OP}] final checks {bname}: rows/order = test_source1, France rows byte-identical to {bname}, "
                 f"US/India rows = recomputed two-tau + one-owner, all matches in candidate_pairs.tsv, official "
                 f"validator --candidate --check-ids; stage to {rel(STAGED[bname])}") as r:
            new, base = _read_lines(final), _read_lines(BASES[bname])
            v11 = _read_lines(ROOT / "output_v11" / "matching_results.tsv")
            assert len(new) == len(base) == len(v11) and new[0] == base[0] == v11[0]
            ids_new = [x.partition("\t")[0] for x in new[1:]]
            assert ids_new == [x.partition("\t")[0] for x in v11[1:]] == s1["entity_id"].to_list()
            assert all(x.count("\t") == 1 for x in new[1:])
            fr_same = all(n == b for n, b in zip(new[1:], base[1:]) if ctry_of[n.partition("\t")[0]] == "France")
            usin_ok = all(n == f"{sid}\t{exp.get(sid, '')}" for n in new[1:]
                          for sid in (n.partition("\t")[0],) if ctry_of[sid] in ("US", "India"))
            other = [n for n in new[1:] if ctry_of[n.partition("\t")[0]] not in ("US", "India", "France")]
            usin_rows[bname] = [n for n in new[1:] if ctry_of[n.partition("\t")[0]] in ("US", "India")]
            pairs = [(sid, rid) for n in new[1:] for sid, _, rest in (n.partition("\t"),) if rest
                     for rid in rest.split(",")]
            pdf = pl.DataFrame(pairs, schema=["s1_id", "rec_id"], orient="row")
            outside = pdf.join(cand, on=["s1_id", "rec_id"], how="anti").height
            verdict, vtxt = _run_validator(final, final.parent)
            (final.parent / "validator_full.out").write_text(vtxt, encoding="utf-8")
            n_changed = sum(n != b for n, b in zip(new[1:], base[1:]))
            n_changed_c = {c: sum(n != b for n, b in zip(new[1:], base[1:]) if ctry_of[n.partition("\t")[0]] == c)
                           for c in ("US", "India", "France")}
            r.nums.update(france_rows_byte_identical=fr_same, usin_rows_as_recomputed=usin_ok,
                          rows_other_country=len(other), rows_changed_vs_base=n_changed,
                          **{f"rows_changed_{c}": v for c, v in n_changed_c.items()},
                          pred_pairs=pdf.height, dup_pairs=pdf.height - pdf.unique().height,
                          pairs_outside_candidates=outside,
                          empty_rows=sum(1 for x in new[1:] if not x.partition("\t")[2]), validator=verdict,
                          sha256=sha256(final), bytes=final.stat().st_size)
            assert fr_same and usin_ok and not other and outside == 0 and r.nums["dup_pairs"] == 0 and \
                verdict == "PASS", r.nums
            if bname == "B1":
                assert usin_rows["B1"] == usin_rows["B0"], "US/India rows differ between the B0- and B1-based files"
                r.nums["usin_rows_equal_B0_file"] = True
            STAGED[bname].mkdir(parents=True, exist_ok=True)
            dst = STAGED[bname] / "matching_results.tsv"
            if dst.exists() and sha256(dst) != r.nums["sha256"] and not FORCE:
                raise FileExistsError(f"{dst} exists with different content (staged earlier); not overwritten "
                                      f"(--force to replace)")
            shutil.copyfile(final, dst)
            assert sha256(STAGED[bname] / "matching_results.tsv") == r.nums["sha256"]
            res_set(["file", test_op(), bname, "final"], dict(r.nums, path=rel(final), staged=rel(STAGED[bname] /
                                                                                     "matching_results.tsv"),
                                                   base=rel(BASES[bname]), base_sha256=sha256(BASES[bname]),
                                                   policy={k: list(v) for k, v in pol.items()}, test_op=test_op(),
                                                   validator_tail=vtxt[-600:]))
            r.outs += [rel(final), rel(STAGED[bname] / "matching_results.tsv")]


STAGES = {"repro_t03": stage_repro_t03, "train_rows": stage_train_rows, "train_s1": stage_train_s1, "s2": stage_s2,
          "evaluate": stage_evaluate, "checks": stage_checks, "tune": stage_tune, "bag": stage_bag,
          "predict_test": stage_predict_test, "build_file": stage_build_file}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="train_rows,train_s1,s2,evaluate,checks")
    ap.add_argument("--universes", default=None, help="train_rows: comma list (default all; smoke: US_A)")
    ap.add_argument("--countries", default=None, help="predict_test: comma list (default all)")
    ap.add_argument("--configs", default=None, help="tune: comma list of " + ",".join(TUNE_GRID))
    ap.add_argument("--extra", default=os.environ.get("V12_EXTRA", ""), help="extra pair-feature parquet files")
    ap.add_argument("--variant", default=os.environ.get("V12_VARIANT", ""),
                    help="stage-1 config: TUNE_GRID name (models in op_t03full_<variant>) or a free tag (e.g. ce)")
    ap.add_argument("--smoke", action="store_true", help="small end-to-end run into the scratch dir")
    ap.add_argument("--max-queries", type=int, default=0, help="train_rows: sampled training queries per universe")
    ap.add_argument("--force", action="store_true", help="redo work whose outputs exist")
    a = ap.parse_args()
    V.MEM.start()
    configure(smoke=a.smoke, max_queries=a.max_queries or (3000 if a.smoke else 0), variant=a.variant, force=a.force)
    if a.extra:
        configure_extras(a.extra.split(","))
    for st in a.stages.split(","):
        if st == "train_rows":
            us = tuple(a.universes.split(",")) if a.universes else (("US_A",) if a.smoke else UNIVERSES)
            stage_train_rows(us)
        elif st == "predict_test":
            stage_predict_test(a.countries.split(",") if a.countries else None)
        elif st == "tune":
            stage_tune(a.configs.split(",") if a.configs else None)
        else:
            STAGES[st]()
    say(f"process peak RSS {V.MEM.peak:.1f} GB")


if __name__ == "__main__":
    main()
