"""France v4 = the France v3 recipe (v2 recipe: real t03full training rows + synthetic FR_v2 folds 1-4, `sub1_sim`)
with the xlm-roberta-large cross-encoder features `cexl` / `cexl_gap_q` INSTEAD of the MiniLM `ce` / `ce_gap_q`:
shared plumbing.

Paths (v2 / v3 / cexl files are only read, never written):
    work dir   data_cache/fr/v4/          (model_v4/, pred_test_France_v4.parquet, taus_v4.json, sub/)
    log        eda_outputs/11_france_v4.log            (one line per run)
    results    eda_outputs/11_france_v4_results.json   (build records of syn_FR_v2 / syn_FR_b1 are copied in
                                                         read-only from 08_france_v2_results.json so syn_ents() works)
Feature lists: L2V4 = v1.1's 72 stage-1 features + sub1_sim + cexl + cexl_gap_q; L3V4 = v1.1's stage-2 list + the same 3.

cexl sources (data_cache/cexl/, written by src/v1/cexl_import.py; the column `cexl` there already follows the import's
rule, which is the rule v4 needs):
  real train (US/India folds 1-4)  ce_extra_cexl.parquet: the OTHER group's model (group A rows <- model B, B <- A) = OOF
  real val fold 0 / test US+India  ce_extra_cexl.parquet: mean of model A and model B (neither trained on them)
  synthetic FR_v2 / FR_b1          cexl_syn_<tag>.parquet: folds 1-2 (group A) <- model B, folds 3-4 (group B) <- model A,
                                   fold 0 <- mean(A, B)
  test France                      cexl_test_France.parquet: S1 of synthetic folds 1-2 <- model B, 3-4 <- model A,
                                   fold 0 <- mean(A, B)
Each group's model trained on its own group's synthetic rows and on its own group's B1-pseudo-labelled test France pairs,
so the other group's model is the only score comparable with the synthetic training rows; never the mean for A/B rows.
`cexl_gap_q` = max cexl over the query's pairs - cexl (per source).
Imports v2_common first (it pins every thread variable to 8 and loads the B / synth plumbing), then re-points the shared
Run log / results file to v4's own files.
"""
from __future__ import annotations

from src.france import v2_common as VC  # noqa: I001

import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

SP = VC.SP
ROOT = VC.ROOT
CACHE = VC.CACHE
V4 = CACHE / "fr" / "v4"
V4.mkdir(parents=True, exist_ok=True)
V3 = CACHE / "fr" / "v3"                          # read-only (v3 / v2 / b1 synthetic-val scores, v3 model)
CEXL = CACHE / "cexl"                             # read-only
LOG = ROOT / "eda_outputs" / "11_france_v4.log"
RES = ROOT / "eda_outputs" / "11_france_v4_results.json"
SCRATCH = Path(os.environ.get("FRV4_SCRATCH", str(ROOT / "work" / "scratch" / "frv4")))
CX = "cexl"
CX_FEATS = ["cexl", "cexl_gap_q"]
K = ["s1_id", "rec_id"]
FEAT = VC.FEAT
CX_FILES = {"real": CEXL / "ce_extra_cexl.parquet",
            "FR_v2": CEXL / "cexl_syn_FR_v2.parquet",
            "FR_b1": CEXL / "cexl_syn_FR_b1.parquet",
            "test_France": CEXL / "cexl_test_France.parquet"}


def repoint():
    """Shared Run log / results -> v4's files (call again after importing any v2 / v3 module, which re-asserts its own)."""
    SP.LOG, SP.RES = LOG, RES
    VC.LOG, VC.RES = LOG, RES


def seed_builds(tags=("FR_v2", "FR_b1")):
    """Copy the synthetic-universe build records (read-only source: 08_france_v2_results.json) into v4's results."""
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


def feats():
    """(L2V4, L3V4, base cols) = v2's lists + cexl + cexl_gap_q; base cols = every non-extra column the paths carry."""
    L2, L3, cols = VC.feats()
    return L2 + CX_FEATS, L3 + CX_FEATS, cols


def cx_table(source: str) -> pl.DataFrame:
    """(s1_id, rec_id, cexl, cexl_gap_q) of a source: 'real' (US/India train OOF + val + test), 'FR_v2' / 'FR_b1'
    (synthetic, all folds), 'test_France'."""
    return pl.read_parquet(CX_FILES[source], columns=K + CX_FEATS)


def attach_cx(df: pl.DataFrame, cx: pl.DataFrame, strict: bool = True) -> pl.DataFrame:
    """df + cexl, cexl_gap_q joined by (s1_id, rec_id); strict = every row must have a score."""
    x = df.drop([c for c in CX_FEATS if c in df.columns]).join(cx, on=K, how="left", maintain_order="left")
    assert x.height == df.height
    if strict:
        miss = int(x[CX].null_count())
        assert miss == 0, f"{miss} rows without {CX}"
    return x


def log_line(what: str, status: str = "OK", nums: str = "-", outs: str = "-", sec: float = 0.0, start=None):
    t = SP.now()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{start or t} | {t} | {sec:.0f}s | {what} | {status} | {nums} | out: {outs} | -\n")
