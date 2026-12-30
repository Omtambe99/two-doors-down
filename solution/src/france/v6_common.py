"""France v6 = France v5 (v4's stage-1 recipe + rc stage 2) + PSEUDO-LABEL SELF-TRAINING on real test France:
shared plumbing.

v5's training rows (real US/India t03full folds 1-4 + synthetic FR_v2 folds 1-4) PLUS pseudo-labelled real test-France
kept pairs:  y = 1 if v5's final p >= 0.98 AND the pair is a France prediction of upload_queue/25_FCXRC_FRV5,
             y = 0 if p <= 0.02, otherwise excluded (the "uncertain band").
Pseudo-folds = the France S1 fold table data_cache/fr/ovh/syn_FR_v2/folds.parquet (a hash split of the 259,452 real test
France S1 shared by both synthetic universes and by the cexl groups A = folds 1-2, B = folds 3-4):
  folds 1-4  training rows; the OOF fold model k (trained on every row with fold != k) scores them exactly like the
             real rows, and stage 2 trains on that OOF p;
  fold 0     NEVER trained on (51,515 S1 = 19.9%): the held-out pseudo-fold that measures agreement with v5's
             confident labels and the movement of the uncertain band on unseen S1.
  (A fresh hash split would put the synthetic-val S1 (= fold 0) into training through their real test pairs and
  contaminate the gate; and a pseudo row's cexl must be the other cexl group's model, which this table defines.)
Stage 1 is retrained (v4 recipe: v1 params, early stop on 5% held-out training queries, 4 OOF fold models) on the
enlarged row set; stage 2 = v5's recipe (v4 recipe + the 5 rc features).  Features = v5's list:
  L2 = v1.1's 72 + sub1_sim + cexl + cexl_gap_q;  L3 = v1.1's stage-2 list + the same 3 + RC_FEATS.
cexl of test France rows = data_cache/cexl/cexl_test_France.parquet (= france_cexl.parquet's `cexl`: S1 of folds 1-2
<- model B, folds 3-4 <- model A, fold 0 <- mean(A, B); checked equal), never the A/B mean for a group A/B row.

Paths (v4 / v5 / cexl / rc files are only read):
    work dir   data_cache/fr/v6/          s1/ (stage 1 + OOF + s2_train), model_<name>/ (stage 2), sub/
    log        eda_outputs/13_france_v6.log            (one line per run)
    results    eda_outputs/13_france_v6_results.json
    scratch    work/scratch/frv6/ (train_rows_v6.parquet: the stage-1 row table, not a deliverable)
Threads: 12 (LightGBM); polars stays at v2_common's 8.
"""
from __future__ import annotations

from src.france import v4_common as C4  # noqa: I001

import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

VC = C4.VC
SP = C4.SP
ROOT = C4.ROOT
CACHE = C4.CACHE
V4 = C4.V4
M4 = V4 / "model_v4"                              # read only
V5 = CACHE / "fr" / "v5"                          # read only
M5 = V5 / "model_v5r30"                           # read only (v5's stage 2 + synthetic-val scores)
V6 = CACHE / "fr" / "v6"
V6.mkdir(parents=True, exist_ok=True)
S1D = V6 / "s1"
S1D.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "eda_outputs" / "13_france_v6.log"
RES = ROOT / "eda_outputs" / "13_france_v6_results.json"
SCRATCH = Path(os.environ.get("FRV6_SCRATCH", str(ROOT / "work" / "scratch" / "frv6")))
SCRATCH.mkdir(parents=True, exist_ok=True)
TR_ROWS_V4 = C4.SCRATCH / "train_rows_v4.parquet"   # v4's stage-1 row table (scratch copy written by v4_train; read)
TR_ROWS_V6 = SCRATCH / "train_rows_v6.parquet"      # v4's rows + the pseudo-labelled test France rows
N_THREADS = 12
K = ["s1_id", "rec_id"]
FEAT = C4.FEAT
CX_FEATS = C4.CX_FEATS
REAL_U = ("US_A", "US_B", "IN")
FR_TEST = "FR_test"
TRAIN_U = list(REAL_U) + ["FR_v2", FR_TEST]
V4_TAUS = (0.40, 0.71)
V5_TAUS = (0.56, 0.73)                              # v5's deployed France taus (taus_v5r30.json, pooled rule)
V5_REF = {"FR_v2": 0.98743, "FR_b1": 0.98783}       # v5 at 0.56/0.73 (12_france_v5.md; recomputed exactly in gate)
GATE_TOL = 0.0002                                   # gate: synthetic val >= v5 - GATE_TOL on both sets
AGREE_BAR = 0.98                                    # gate: held-out pseudo-fold agreement with v5's confident labels
EVAL_SEED = 3
TRAIN_SEEDS = {0: 7, 1: 11, 2: 13}                  # stage-2 seed -> real-pool thinning hash seed (0 / 1 = rc_run)
REAL_THIN = 0.30                                    # rc_run's training thinning for real US/India rows (v5: same)
FR_THIN = 0.0                                       # France pools: test France is denser than every synthetic pool
POS_P, NEG_P = 0.98, 0.02
P_FLOOR = 0.001
FILE25 = ROOT / "upload_queue" / "25_FCXRC_FRV5" / "matching_results.tsv"
SHA25 = "9fa41e317c80b8cf7116387aaafe693bc68ab94667905794d051b4e8df6d6bbf"
PRED_V5 = V5 / "pred_test_France_v5r30.parquet"
FR_FOLDS = CACHE / "fr" / "ovh" / "syn_FR_v2" / "folds.parquet"
FR_FOLDS_B1 = CACHE / "fr" / "ovh" / "syn_FR_b1" / "folds.parquet"
PSEUDO = V6 / "pseudo.parquet"


def repoint():
    """Shared Run log / results -> v6's files (call again after importing any v2 / v3 / v4 / v5 module)."""
    SP.LOG, SP.RES = LOG, RES
    VC.LOG, VC.RES = LOG, RES
    C4.LOG = LOG                                     # C4.RES stays v4's results file (read only here)


def seed_builds(tags=("FR_v2", "FR_b1")):
    src = ROOT / "eda_outputs" / "08_france_v2_results.json"
    b = json.loads(src.read_text(encoding="utf-8"))
    r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    ch = not RES.exists()
    for t in tags:
        if t in b.get("build", {}) and t not in r.get("build", {}):
            r.setdefault("build", {})[t] = b["build"][t]
            ch = True
    if ch:
        RES.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


repoint()
seed_builds()

Run = SP.Run
say = SP.say
res_set = SP.res_set
rel = SP.rel
syn_dir = SP.syn_dir


def res_get(path: list[str], default=None):
    r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for k in path:
        if not isinstance(r, dict) or k not in r:
            return default
        r = r[k]
    return r


def ftag(frac: float) -> str:
    return f"t{int(round(frac * 100)):02d}"


def mdir(name: str) -> Path:
    d = V6 / f"model_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_atomic(df: pl.DataFrame, path: Path, **kw):
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp, **kw)
    os.replace(tmp, path)


def load_s1():
    """(m1, L2) = v6's full stage-1 model and its feature list."""
    import lightgbm as lgb
    m1 = lgb.Booster(model_file=str(S1D / "s1_full.txt"))
    return m1, m1.feature_name()


def load_s1_fold(k: int):
    import lightgbm as lgb
    return lgb.Booster(model_file=str(S1D / f"s1_fold{k}.txt"))


def load_m2(name: str):
    import lightgbm as lgb
    m = lgb.Booster(model_file=str(mdir(name) / "s2_model.txt"))
    return m, m.feature_name()


def fr_folds() -> pl.DataFrame:
    """The France S1 fold table (s1_id, fold Int16), checked equal between the two synthetic universes."""
    a = pl.read_parquet(FR_FOLDS)
    b = pl.read_parquet(FR_FOLDS_B1)
    j = a.join(b, on="s1_id", how="full", suffix="_b1", coalesce=True)
    assert j["fold"].null_count() == 0 and j["fold_b1"].null_count() == 0 and int((j["fold"] != j["fold_b1"]).sum()) == 0
    return a.select("s1_id", pl.col("fold").cast(pl.Int16))
