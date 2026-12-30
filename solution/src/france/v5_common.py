"""France v5 = France v4 (src/france/v4_*.py, data_cache/fr/v4/, read only) + record-competition (rc) stage-2 features
computed from v4's OWN stage-1 scores (definitions: src/v1/rc_features.py): shared plumbing.

v5 keeps v4's stage 1 unchanged (data_cache/fr/v4/model_v4/s1_full.txt + s1_fold{1-4}.txt + oof.parquet) and retrains
only stage 2 on v4's stage-2 training rows + the 5 rc features.

Claimant pools (label-free; stage-1 p only; a claimant = every kept pair of every OTHER S1 of the same universe):
  real US_A / US_B / IN (training rows)  v4 OOF p of the training queries (folds 1-4, model_v4/oof.parquet), thinned
                                         like rc_run (hash-selected share of training queries dropped from the pool),
                                         + v4 full-model p of the val fold-0 queries (t03 kept val rows; never thinned)
  synthetic FR_v2 (training rows)        v4 OOF p of folds 1-4 (model_v4/oof.parquet), thinned (share set to match
                                         test France density) + v4 full-model p of fold 0 (never thinned)
  synthetic FR_v2 val (fold 0)           same pool; the training claimants thinned at the eval fraction (hash seed 3)
  synthetic FR_b1 val (fold 0)           v4 never trained on FR_b1: full-model p of every fold; folds 1-4 thinned at
                                         the eval fraction, fold 0 kept
  test France                            v4 full-model p1 of ALL test France S1 (data_cache/fr/v4/pred_test_France_v4)

Paths (v4 / v3 / v2 / cexl / rc files are only read):
    work dir   data_cache/fr/v5/
    log        eda_outputs/12_france_v5.log            (one line per run)
    results    eda_outputs/12_france_v5_results.json   (build records of syn_FR_v2 / syn_FR_b1 copied read-only from
                                                         08_france_v2_results.json so syn_ents() works)
Threads: 12 (LightGBM num_threads / predict); polars stays at v2_common's 8.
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
V5 = CACHE / "fr" / "v5"
V5.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "eda_outputs" / "12_france_v5.log"
RES = ROOT / "eda_outputs" / "12_france_v5_results.json"
SCRATCH = Path(os.environ.get("FRV5_SCRATCH", str(ROOT / "work" / "scratch" / "frv5")))
TR_ROWS_V4 = C4.SCRATCH / "train_rows_v4.parquet"   # v4's stage-1 row table (scratch copy written by v4_train; read)
N_THREADS = 12
K = ["s1_id", "rec_id"]
FEAT = C4.FEAT
CX_FEATS = C4.CX_FEATS
REAL_U = ("US_A", "US_B", "IN")
V4_REF = {"FR_v2": 0.98590, "FR_b1": 0.98609}      # v4 at its deployed taus 0.40/0.71 (11_france_v4.md)
V4_TAUS = (0.40, 0.71)
EVAL_SEED = 3
TRAIN_SEEDS = {0: 7, 1: 11}                          # stage-2 seed -> training-pool thinning hash seed (= rc_run)
REAL_THIN = 0.30                                     # rc_run's training thinning for real US/India rows


def repoint():
    """Shared Run log / results -> v5's files (call again after importing any v2 / v3 / v4 module)."""
    SP.LOG, SP.RES = LOG, RES
    VC.LOG, VC.RES = LOG, RES
    C4.LOG = LOG                                     # C4.RES stays v4's results file (read only here)


def v4_res(path: list[str], default=None):
    """A number of v4's results file eda_outputs/11_france_v4_results.json (read only)."""
    r = json.loads((ROOT / "eda_outputs" / "11_france_v4_results.json").read_text(encoding="utf-8"))
    for k in path:
        if not isinstance(r, dict) or k not in r:
            return default
        r = r[k]
    return r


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


def load_v4_models():
    """(m1, m2, L2, L3) of v4 (read only)."""
    import lightgbm as lgb
    m1 = lgb.Booster(model_file=str(M4 / "s1_full.txt"))
    m2 = lgb.Booster(model_file=str(M4 / "s2_model.txt"))
    return m1, m2, m1.feature_name(), m2.feature_name()


def mdir(name: str) -> Path:
    d = V5 / f"model_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_atomic(df: pl.DataFrame, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)
