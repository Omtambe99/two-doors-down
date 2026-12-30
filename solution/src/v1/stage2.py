"""v1 phase A3: stage-2 "extension" model on top of out-of-fold stage-1 scores.

Target: v0's largest loss bucket, "committed, top-1 right, extension imperfect" (1.63 pt US / 3.62 pt India).
Report: eda_outputs/04c_stage2.md. Run log: eda_outputs/04c_stage2.log. Work files: data_cache/v1/.
Driver: python -m src.v1.run_stage2 --stages oof,feats,train2,eval,...

Protocol (WORKLOG section 9):
  * Stage 1 = v0 LightGBM (v0 params, v0 FEATURES minus ctry_code), trained only on role=='train' queries (folds 1-4).
  * Out-of-fold stage-1 scores for training queries: 4-fold cross-fitting BY the split's fold id (1..4): the model for
    fold k is trained on the training queries of the three other folds and predicts fold k.
  * Val (fold 0) is scored by a stage-1 model trained on all training queries of folds 1-4. Nothing is fit on fold 0.
  * Stage-2 features are computed per query from the stage-1 scores of that query's candidates plus record-vs-record
    string comparisons among those candidates (label-free, no record identity). Training queries use their OOF p,
    val/test queries use the p of the full stage-1 model. Stage-2 = LightGBM on v0 features + stage-2 features.

Public API (see also run_stage2.py):
  s2_features(pairs, recs, conf=0.5, max_h=10, chunk_q=40_000) -> DataFrame
      pairs: one row per (s1_id, rec_id) candidate with column p (stage-1 score) [+ any extra columns, carried along]
      recs : record table REC_COLS (rec_id, name_latin, addr_clean, addr_tokens, house_number, legal_form,
             addr_numbers, src), see load_records
      returns pairs + S2_FEATURES + S2_FEATURES_NUM columns (row order: sorted by s1_id, p desc).
  load_records(rec_ids, split='train') -> record strings from data_cache/norm_{split}_s2/s3.parquet
"""
from __future__ import annotations

import datetime as _dt
import gc
import os
import sys
import time
from pathlib import Path

N_THREADS = int(os.environ.get("S2_THREADS", "8"))
os.environ.setdefault("BV0_THREADS", str(N_THREADS))
os.environ["POLARS_MAX_THREADS"] = str(N_THREADS)
os.environ["OMP_NUM_THREADS"] = str(N_THREADS)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from rapidfuzz import fuzz, process  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import src.baseline_v0 as B  # noqa: E402  (imported, never edited: FEATURES, LGB_PARAMS, policy grid, exact scorer)
from src.split import load_split  # noqa: E402

CACHE = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
V0 = CACHE / "03d"
WORK = CACHE / "v1"
WORK.mkdir(parents=True, exist_ok=True)
LOG = OUT / "04c_stage2.log"

S1_FEATURES = [f for f in B.FEATURES if f != "ctry_code"]  # 41 v0 features, country is an open set
S1_ROUNDS = 1400
LGB_PARAMS = dict(B.LGB_PARAMS, num_threads=N_THREADS)

S2_FEATURES = [
    # stage-1 score structure of the query
    "p", "rk", "is_top1", "p_top1", "p_2nd", "gap_top1", "gap_next", "gap_prev", "n_ge03", "n_ge05", "n_ge09",
    "sum_p", "sum_p_others",
    # candidate vs the query's top-1 record (null on the top-1 itself)
    "t1_name_tset", "t1_name_ratio", "t1_addr_jacc", "t1_addr_tset", "t1_hn", "t1_same_src", "t1_dup",
    "t1_addr_eq", "t1_legal", "t1_hn_rel", "t1_hn_absdiff",
    # candidate vs the other confident candidates (p >= conf, excluding itself)
    "n_conf_oth", "cf_name_tset_max", "cf_name_tset_wm", "cf_addr_jacc_max", "cf_addr_jacc_wm",
    "cf_addr_tset_max", "cf_addr_tset_wm", "cf_dup_any", "cf_n_same_src",
    # query-level: how the accepted top-1 relates to the query (its v0 features) and the candidate's difference
    "t1q_addr_jacc", "t1q_addr_tset", "t1q_name_tset", "t1q_name_ratio", "t1q_hn", "t1q_num_extra",
    "d_addr_jacc", "d_addr_tset", "d_name_tset", "d_name_ratio",
    # look-alike pressure: candidates whose name is a near copy of the top-1's (token_set >= 90)
    "n_like90",
]
# round-2 additions (record-vs-record number agreement); S2_FEATURES itself is frozen so saved round-1 models still load
S2_FEATURES_NUM = ["t1_num_jacc", "t1_num_extra", "cf_num_jacc_max", "cf_num_extra_min"]
T1Q = ["addr_jacc", "addr_tset", "name_tset", "name_ratio", "hn", "num_extra"]  # v0 features copied from the top-1
REC_COLS = ["rec_id", "name_latin", "addr_clean", "addr_tokens", "house_number", "legal_form", "addr_numbers",
            "src"]


# ======================================================================================================================
# Logging: one line per run in eda_outputs/04c_stage2.log
# ======================================================================================================================
def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rss_gb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e9


def say(*a):
    print(f"[{now()} rss={rss_gb():.1f}G]", *a, flush=True)


class Run:
    """with Run('what ran') as r: ...; r.nums['key'] = value; r.outs.append(path)  -> appends one log line."""

    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def __enter__(self):
        self.start, self.t0 = now(), time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        status = "OK" if et is None else f"FAILED {et.__name__}: {ev}"
        nums = "; ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        line = (f"{self.start} -> {now()} ({time.time() - self.t0:.0f}s) | {self.what} | {status} | {nums} | "
                f"out: {', '.join(self.outs) if self.outs else '-'} | peak_rss~{rss_gb():.1f}G\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status)
        return False


# ======================================================================================================================
# Loading v0 artifacts
# ======================================================================================================================
def split_meta() -> pl.DataFrame:
    return load_split().select("s1_id", "universe", "country", "fold", "sub", "role", "t")


def load_pairs(role: str, columns: list[str], universes=("US_A", "US_B", "IN")) -> pl.DataFrame:
    """v0 pair rows (data_cache/03d/feat_{U}.parquet) of queries with the given role, + split meta columns.
    The early files store the v0 feature ctry_code as 'country'; it is never read here."""
    sm = split_meta().filter(pl.col("role") == role)
    out = []
    for U in universes:
        f = pl.read_parquet(V0 / f"feat_{U}.parquet", columns=columns)
        out.append(f.join(sm, on="s1_id", how="inner"))
        del f
    return pl.concat(out, how="vertical_relaxed")


def load_records(rec_ids: pl.Series | None = None, split: str = "train") -> pl.DataFrame:
    """rec_id + normalized strings used by the stage-2 record-vs-record comparisons."""
    frames = []
    for s in ("s2", "s3"):
        f = pl.read_parquet(CACHE / f"norm_{split}_{s}.parquet",
                            columns=["entity_id", "name_latin", "addr_clean", "addr_tokens", "house_number",
                                     "legal_form", "addr_numbers"])
        f = f.rename({"entity_id": "rec_id"}).with_columns(src=pl.lit(s.upper()))
        if rec_ids is not None:
            f = f.join(rec_ids.unique().to_frame("rec_id"), on="rec_id", how="semi")
        frames.append(f)
    return pl.concat(frames).with_columns(
        pl.col("name_latin", "addr_clean", "addr_tokens", "house_number", "legal_form", "addr_numbers").fill_null(""))


# ======================================================================================================================
# Stage 1: LightGBM (v0 params) with out-of-fold cross-fitting inside folds 1-4
# ======================================================================================================================
def train_s1(X: np.ndarray, y: np.ndarray, rounds: int = S1_ROUNDS, features=S1_FEATURES):
    import lightgbm as lgb
    d = lgb.Dataset(X, y, feature_name=list(features), free_raw_data=True)
    return lgb.train(LGB_PARAMS, d, rounds)


# ======================================================================================================================
# Stage-2 features
# ======================================================================================================================
def _tok_jacc(a: str, b: str) -> pl.Expr:
    la = pl.col(a).str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    lb = pl.col(b).str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    inter = la.list.set_intersection(lb).list.len()
    uni = la.list.set_union(lb).list.len()
    return (inter / pl.max_horizontal(uni, 1)).cast(pl.Float32)


def _rec_sims(x: pl.DataFrame) -> pl.DataFrame:
    """x has a_* and b_* record columns (REC_COLS minus rec_id). Returns row-aligned record-vs-record similarities."""
    na, nb = x["a_name_latin"].to_list(), x["b_name_latin"].to_list()
    aa, ab = x["a_addr_clean"].to_list(), x["b_addr_clean"].to_list()
    w = N_THREADS
    sims = dict(
        name_tset=process.cpdist(na, nb, scorer=fuzz.token_set_ratio, workers=w, dtype=np.float32),
        name_ratio=process.cpdist(na, nb, scorer=fuzz.ratio, workers=w, dtype=np.float32),
        addr_tset=process.cpdist(aa, ab, scorer=fuzz.token_set_ratio, workers=w, dtype=np.float32),
    )
    del na, nb, aa, ab
    hn_miss = (pl.col("a_house_number").is_null() | pl.col("b_house_number").is_null()
               | (pl.col("a_house_number") == "") | (pl.col("b_house_number") == ""))
    na_ = pl.col("a_addr_numbers").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    nb_ = pl.col("b_addr_numbers").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    n_int = na_.list.set_intersection(nb_).list.len()
    n_uni = na_.list.set_union(nb_).list.len()
    f = x.select(
        addr_jacc=_tok_jacc("a_addr_tokens", "b_addr_tokens"),
        num_jacc=(n_int / pl.max_horizontal(n_uni, 1)).cast(pl.Float32),
        num_extra=(n_uni - n_int).cast(pl.Int16),
        hn=pl.when(hn_miss).then(0).when(pl.col("a_house_number") == pl.col("b_house_number")).then(1).otherwise(2)
        .cast(pl.Int8),
        same_src=(pl.col("a_src") == pl.col("b_src")).cast(pl.Int8),
        dup=((pl.col("a_name_latin") == pl.col("b_name_latin")) & (pl.col("a_addr_clean") == pl.col("b_addr_clean"))
             & (pl.col("a_name_latin") != "")).cast(pl.Int8),
        addr_eq=((pl.col("a_addr_clean") == pl.col("b_addr_clean")) & (pl.col("a_addr_clean") != "")).cast(pl.Int8),
        legal=pl.when((pl.col("a_legal_form") == "") & (pl.col("b_legal_form") == "")).then(0)
        .when((pl.col("a_legal_form") == "") | (pl.col("b_legal_form") == "")).then(1)
        .when(pl.col("a_legal_form") == pl.col("b_legal_form")).then(2).otherwise(3).cast(pl.Int8),
        # 0 missing, 1 equal, 2 one is a prefix of the other (digit truncation = noise), 3 other conflict (+K decoys)
        hn_rel=pl.when(hn_miss).then(0).when(pl.col("a_house_number") == pl.col("b_house_number")).then(1)
        .when(pl.col("a_house_number").str.starts_with(pl.col("b_house_number"))
              | pl.col("b_house_number").str.starts_with(pl.col("a_house_number"))).then(2).otherwise(3).cast(pl.Int8),
        hn_absdiff=(pl.col("a_house_number").cast(pl.Int64, strict=False)
                    - pl.col("b_house_number").cast(pl.Int64, strict=False)).abs().clip(0, 10_000).cast(pl.Float32),
    )
    return f.with_columns(**{k: pl.Series(v) for k, v in sims.items()})


def score_structure(pairs: pl.DataFrame) -> pl.DataFrame:
    """Sort by (s1_id, p desc) and add the stage-1 score-structure features."""
    x = pairs.sort(["s1_id", "p", "rec_id"], descending=[False, True, False])
    return x.with_columns(
        rk=pl.int_range(pl.len()).over("s1_id").cast(pl.Int16),
        p_top1=pl.col("p").first().over("s1_id"),
        p_2nd=pl.col("p").slice(1, 1).first().over("s1_id"),
        gap_next=(pl.col("p") - pl.col("p").shift(-1).over("s1_id").fill_null(0.0)),
        gap_prev=(pl.col("p").shift(1).over("s1_id") - pl.col("p")),
        n_ge03=(pl.col("p") >= 0.3).sum().over("s1_id").cast(pl.Int16),
        n_ge05=(pl.col("p") >= 0.5).sum().over("s1_id").cast(pl.Int16),
        n_ge09=(pl.col("p") >= 0.9).sum().over("s1_id").cast(pl.Int16),
        sum_p=pl.col("p").sum().over("s1_id"),
    ).with_columns(
        is_top1=(pl.col("rk") == 0).cast(pl.Int8),
        gap_top1=pl.col("p_top1") - pl.col("p"),
        sum_p_others=pl.col("sum_p") - pl.col("p"),
        **{f"t1q_{c}": pl.col(c).first().over("s1_id") for c in T1Q if c in pairs.columns},
    ).with_columns(
        **{f"d_{c}": (pl.col(c) - pl.col(f"t1q_{c}")).cast(pl.Float32) for c in T1Q[:4] if c in pairs.columns},
    )


def s2_features(pairs: pl.DataFrame, recs: pl.DataFrame, conf: float = 0.5, max_h: int = 10,
                chunk_q: int = 40_000, verbose: bool = False) -> pl.DataFrame:
    """Stage-2 features for every (s1_id, rec_id, p) candidate row (see module docstring).

    Anchors H(q) = the query's top-1 record plus every candidate with p >= conf among its top max_h ranks.
    For each candidate c and anchor h != c: record-vs-record similarities. t1_* = vs the top-1 (null on the top-1),
    cf_* = max and p-weighted mean over anchors with p >= conf (null if there is none besides c).
    """
    x = score_structure(pairs)
    rec = recs.select(REC_COLS)
    qids = x.select("s1_id").unique(maintain_order=True)["s1_id"]
    out = []
    for c0 in range(0, len(qids), chunk_q):
        t0 = time.time()
        xc = x.join(qids.slice(c0, chunk_q).to_frame("s1_id"), on="s1_id", how="semi")
        anc = (xc.filter((pl.col("rk") == 0) | ((pl.col("p") >= conf) & (pl.col("rk") < max_h)))
               .select("s1_id", h_rec=pl.col("rec_id"), h_rk=pl.col("rk"), h_p=pl.col("p")))
        cr = (xc.select("s1_id", "rec_id", "rk").join(anc, on="s1_id", how="inner")
              .filter(pl.col("rk") != pl.col("h_rk")))
        a = cr.select("rec_id").join(rec, on="rec_id", how="left", maintain_order="left").drop("rec_id")
        b = cr.select(pl.col("h_rec").alias("rec_id")).join(rec, on="rec_id", how="left",
                                                               maintain_order="left").drop("rec_id")
        xx = pl.concat([a.rename({k: f"a_{k}" for k in a.columns}), b.rename({k: f"b_{k}" for k in b.columns})],
                       how="horizontal")
        del a, b
        sims = _rec_sims(xx)
        del xx
        cr = pl.concat([cr, sims], how="horizontal")
        del sims
        t1 = cr.filter(pl.col("h_rk") == 0).select(
            "s1_id", "rec_id", t1_name_tset="name_tset", t1_name_ratio="name_ratio", t1_addr_jacc="addr_jacc",
            t1_addr_tset="addr_tset", t1_hn="hn", t1_same_src="same_src", t1_dup="dup", t1_addr_eq="addr_eq",
            t1_legal="legal", t1_hn_rel="hn_rel", t1_hn_absdiff="hn_absdiff", t1_num_jacc="num_jacc",
            t1_num_extra="num_extra")
        w = pl.col("h_p")
        cf = (cr.filter(pl.col("h_p") >= conf).group_by("s1_id", "rec_id").agg(
            n_conf_oth=pl.len().cast(pl.Int16),
            cf_name_tset_max=pl.col("name_tset").max(),
            cf_name_tset_wm=(pl.col("name_tset") * w).sum() / w.sum(),
            cf_addr_jacc_max=pl.col("addr_jacc").max(),
            cf_addr_jacc_wm=(pl.col("addr_jacc") * w).sum() / w.sum(),
            cf_addr_tset_max=pl.col("addr_tset").max(),
            cf_addr_tset_wm=(pl.col("addr_tset") * w).sum() / w.sum(),
            cf_dup_any=pl.col("dup").max(),
            cf_n_same_src=pl.col("same_src").sum().cast(pl.Int16),
            cf_num_jacc_max=pl.col("num_jacc").max(),
            cf_num_extra_min=pl.col("num_extra").min(),
        ))
        xc = (xc.join(t1, on=["s1_id", "rec_id"], how="left").join(cf, on=["s1_id", "rec_id"], how="left")
              .with_columns(pl.col("n_conf_oth").fill_null(0),
                            n_like90=(pl.col("t1_name_tset") >= 90).sum().over("s1_id").cast(pl.Int16)))
        out.append(xc)
        if verbose:
            say(f"  s2 chunk {c0:,}-{c0 + chunk_q:,}: {xc.height:,} rows, {cr.height:,} anchor pairs, "
                f"{time.time() - t0:.1f}s")
        del cr, t1, cf, anc
    res = pl.concat(out)
    del out
    gc.collect()
    f32 = [c for c in S2_FEATURES + S2_FEATURES_NUM if c in res.columns and res.schema[c] == pl.Float64]
    return res.with_columns(pl.col(f32).cast(pl.Float32))
