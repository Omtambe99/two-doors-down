"""BASELINE v0: simplest end-to-end entity-resolution pipeline with a real macro-F0.5 on the validation split.

  python -m src.baseline_v0 --mode val     # block -> features -> LightGBM -> tuned policies -> report numbers (json/csv)
  python -m src.baseline_v0 --mode val --stages train,predict,policies     # any subset, in order
  python -m src.baseline_v0 --mode test    # same pipeline on test -> output/matching_results.tsv + candidate_pairs.tsv
                                           # (needs --mode val stages train+policies first: model + thresholds)
Report: eda_outputs/03d_baseline_v0.md.  Numbers: eda_outputs/03d_results.json + 03d_*.csv.  Work files: data_cache/03d/.

Stages:
  1. Blocking v0, inside each query's universe (src/split.py rules), ALL S1 of the universe are queries:
       name   : exact name key (token-sorted name_latin); pool block <= CAP_NAME, or (key, state) block <= CAP_NAME_ST
       addr   : exact (state, house number + first street word) key, block <= CAP_ADDR;
                + (state, addr_numbers) exact when it holds a >=3-digit number, block <= CAP_ADDR
       tfidf  : name char-3gram TF-IDF (char_wb, max_df 2%), top-TOPK per query within the same state
                + top-TOPK_NULL among state-less pool records (sparse_dot_topn, threshold TFIDF_MIN)
       atfidf : address word TF-IDF (addr_tokens), top-ATOPK within the same state (threshold ATFIDF_MIN)
  2. 42 vectorised pair features (rapidfuzz cpdist + polars list ops); context features (ranks, in-degree, cosine
     gaps) are computed over the candidates of ALL queries of the universe, so they mean the same on val and test.
  3. LightGBM binary classifier on role=='train' queries (200K per country), early stopping on 5% held-out queries.
  4. Policies tuned per country with the exact entity-level scorer: global tau, two thresholds (tau1 gate on the
     top-1 score, tau2 extension). France (no labels) uses thresholds tuned on pooled US+India val.
Resource knobs: BV0_THREADS (default 12) sets polars / rapidfuzz / sparse_dot_topn / LightGBM threads. Peak RAM ~10 GB.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)  # polars concat(how="horizontal") notice (equal heights)
N_THREADS = int(os.environ.get("BV0_THREADS", "12"))
os.environ["POLARS_MAX_THREADS"] = str(N_THREADS)
os.environ["OMP_NUM_THREADS"] = str(N_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from rapidfuzz import fuzz, process  # noqa: E402
from rapidfuzz.distance import JaroWinkler  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sparse_dot_topn import sp_matmul_topn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scorer import breakdown, per_entity_f05  # noqa: E402
from src.split import load_split, record_universe  # noqa: E402

CACHE = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
WORK = CACHE / "03d"
WORK.mkdir(parents=True, exist_ok=True)

# ---------------- blocking constants ----------------
CAP_NAME = 25        # name-key block kept whole if the pool has <= this many records with that key
CAP_NAME_ST = 60     # else keep (name key, state) block if <= this
CAP_ADDR = 40        # address-key blocks
TOPK = 20            # TF-IDF top-k within the query's state
TOPK_NULL = 5        # TF-IDF top-k among pool records without a state
TFIDF_MIN = 0.25     # minimum cosine for a TF-IDF candidate
ATOPK = 10           # address word TF-IDF top-k within the query's state
ATOPK_NULL = 0       # (address pass never searches state-less records: their addresses are mostly empty)
ATFIDF_MIN = 0.30

NORM_COLS = ["entity_id", "country", "name_latin", "name_sorted", "legal_form", "name_alt", "name_is_domain",
             "name_is_handle", "name_script", "addr_clean", "addr_tokens", "house_number", "addr_numbers",
             "state_code", "city", "addr_empty"]
COUNTRY_CODE = {"US": 0.0, "India": 1.0}  # labelled training countries; any other label -> NaN (see stage_test)

LOG_LINES: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG_LINES.append(s)


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name, t0):
        self.t[name] = self.t.get(name, 0.0) + (time.time() - t0)
        return time.time()


TIMER = Timer()


# ======================================================================================================================
# Loading
# ======================================================================================================================
def _prep(df: pl.DataFrame) -> pl.DataFrame:
    """Derived keys used by blocking + features."""
    street = pl.col("addr_clean").str.extract(r"(?:^|[^0-9])0*(\d+)[a-z]?\s+([a-z]{3,})", 1) + " " + \
        pl.col("addr_clean").str.extract(r"(?:^|[^0-9])0*(\d+)[a-z]?\s+([a-z]{3,})", 2)
    return df.with_columns(
        nkey=pl.col("name_latin").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.sort()
        .list.join(" "),
        street=street,
        big_num=pl.col("addr_numbers").str.contains(r"\d{3,}"),
    ).with_columns(
        skey=pl.when(pl.col("street").is_not_null()).then(pl.col("state_code").fill_null("") + "|" + pl.col("street")),
        numkey=pl.when(pl.col("big_num")).then(pl.col("state_code").fill_null("") + "|" + pl.col("addr_numbers")),
    ).drop("big_num")


def load_train_universe(universes: tuple[str, ...]):
    """S1 of the given universe(s) (all roles) + pool of records in any of them (US full density = (US_A, US_B))."""
    spl = load_split().filter(pl.col("universe").is_in(list(universes)))
    s1 = (pl.read_parquet(CACHE / "norm_train_s1.parquet", columns=NORM_COLS)
          .join(spl.select(pl.col("s1_id").alias("entity_id"), "role", "fold", "sub", "universe"), on="entity_id",
                how="inner"))
    ru = record_universe()
    keep = pl.any_horizontal([pl.col(f"in_{u}") for u in universes])
    ids = ru.filter(keep).select(pl.col("rec_id").alias("entity_id"))
    pool = pl.concat([
        pl.read_parquet(CACHE / f"norm_train_{s}.parquet", columns=NORM_COLS).join(ids, on="entity_id", how="semi")
        .with_columns(src=pl.lit(s.upper())) for s in ("s2", "s3")])
    return _prep(s1).with_row_index("q"), _prep(pool).with_row_index("r")


def load_test_country(country: str):
    s1 = pl.read_parquet(CACHE / "norm_test_s1.parquet", columns=NORM_COLS).filter(pl.col("country") == country)
    pool = pl.concat([
        pl.read_parquet(CACHE / f"norm_test_{s}.parquet", columns=NORM_COLS).filter(pl.col("country") == country)
        .with_columns(src=pl.lit(s.upper())) for s in ("s2", "s3")])
    return _prep(s1).with_row_index("q"), _prep(pool).with_row_index("r")


# ======================================================================================================================
# 1. Blocking
# ======================================================================================================================
def _key_pairs(s1: pl.DataFrame, pool: pl.DataFrame, key: str, cap: int, extra: str | None = None) -> pl.DataFrame:
    keys = [key] + ([extra] if extra else [])
    p = pool.select("r", *keys).drop_nulls(keys).filter(pl.col(key) != "")
    p = p.with_columns(_n=pl.len().over(keys)).filter(pl.col("_n") <= cap).drop("_n")
    q = s1.select("q", *keys).drop_nulls(keys).filter(pl.col(key) != "")
    return q.join(p, on=keys, how="inner").select("q", "r")


def fit_tfidf(pool: pl.DataFrame, s1: pl.DataFrame):
    """Name char-3gram TF-IDF (Q: S1 rows, P: pool rows)."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, max_df=0.02, dtype=np.float32,
                          sublinear_tf=True)
    P = vec.fit_transform(pool["name_latin"].to_list()).tocsr()
    Q = vec.transform(s1["name_latin"].to_list()).tocsr()
    return Q, P


def fit_tfidf_addr(pool: pl.DataFrame, s1: pl.DataFrame):
    """Address word TF-IDF on addr_tokens (non-state components)."""
    vec = TfidfVectorizer(analyzer=str.split, min_df=2, max_df=0.02, dtype=np.float32, sublinear_tf=True)
    P = vec.fit_transform(pool["addr_tokens"].fill_null("").to_list()).tocsr()
    Q = vec.transform(s1["addr_tokens"].fill_null("").to_list()).tocsr()
    return Q, P


def _topn(Qs, Ps, k, thr):
    C = sp_matmul_topn(Qs, Ps.T.tocsr(), top_n=k, threshold=thr, n_threads=N_THREADS).tocoo()
    return C.row.astype(np.int64), C.col.astype(np.int64), C.data.astype(np.float32)


def tfidf_pairs(s1: pl.DataFrame, pool: pl.DataFrame, Q, P, topk=TOPK, topk_null=TOPK_NULL,
                thr=TFIDF_MIN) -> pl.DataFrame:
    qs = s1["state_code"].to_numpy(allow_copy=True)
    ps = pool["state_code"].to_numpy(allow_copy=True)
    qs = np.where(qs == None, "", qs).astype(str)  # noqa: E711
    ps = np.where(ps == None, "", ps).astype(str)  # noqa: E711
    out_q, out_r, out_c = [], [], []
    for st in np.unique(qs):
        qi = np.flatnonzero(qs == st)
        pi = np.flatnonzero(ps == st) if st != "" else np.arange(len(ps))
        if len(pi) == 0 or len(qi) == 0:
            continue
        for c0 in range(0, len(qi), 200_000):
            qq = qi[c0:c0 + 200_000]
            a, b, c = _topn(Q[qq], P[pi], topk, thr)
            out_q.append(qq[a]); out_r.append(pi[b]); out_c.append(c)
    pn = np.flatnonzero(ps == "")
    if len(pn) and topk_null > 0:
        for c0 in range(0, Q.shape[0], 200_000):
            qq = np.arange(c0, min(c0 + 200_000, Q.shape[0]))
            a, b, c = _topn(Q[qq], P[pn], topk_null, thr)
            out_q.append(qq[a]); out_r.append(pn[b]); out_c.append(c)
    return pl.DataFrame({"q": np.concatenate(out_q).astype(np.uint32), "r": np.concatenate(out_r).astype(np.uint32),
                         "cos_t": np.concatenate(out_c)})


def block(s1: pl.DataFrame, pool: pl.DataFrame, Q, P, QA=None, PA=None) -> pl.DataFrame:
    """Union of passes -> q, r, via_name, via_addr, via_tfidf, via_atfidf (all queries of the universe)."""
    t0 = time.time()
    pn = pl.concat([_key_pairs(s1, pool, "nkey", CAP_NAME),
                    _key_pairs(s1, pool, "nkey", CAP_NAME_ST, extra="state_code")]).unique()
    pa = pl.concat([_key_pairs(s1, pool, "skey", CAP_ADDR), _key_pairs(s1, pool, "numkey", CAP_ADDR)]).unique()
    t0 = TIMER("block_keys", t0)
    pt = tfidf_pairs(s1, pool, Q, P)
    t0 = TIMER("block_tfidf", t0)
    parts = {"via_name": pn, "via_addr": pa, "via_tfidf": pt.select("q", "r")}
    if QA is not None:
        parts["via_atfidf"] = tfidf_pairs(s1, pool, QA, PA, ATOPK, ATOPK_NULL, ATFIDF_MIN).select("q", "r")
        t0 = TIMER("block_atfidf", t0)
    vias = list(parts)
    c = pl.concat([df.with_columns(pl.col("q", "r").cast(pl.UInt32),
                                   *[pl.lit(int(v == k), pl.Int8).alias(v) for v in vias])
                   for k, df in parts.items()])
    c = c.group_by("q", "r").agg(pl.col(vias).max())
    TIMER("block_union", t0)
    return c.sort("q", "r")


# ======================================================================================================================
# 2. Features
# ======================================================================================================================
def rowdot(Q, P, qi: np.ndarray, ri: np.ndarray, chunk=1_000_000) -> np.ndarray:
    out = np.empty(len(qi), np.float32)
    for c0 in range(0, len(qi), chunk):
        a = Q[qi[c0:c0 + chunk]]
        b = P[ri[c0:c0 + chunk]]
        out[c0:c0 + chunk] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return out


def context_features(c: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame, Q, P, QA, PA) -> pl.DataFrame:
    """Features needing all queries of the universe: cosines, ranks, in-degree, frequencies."""
    t0 = time.time()
    qi, ri = c["q"].to_numpy().astype(np.int64), c["r"].to_numpy().astype(np.int64)
    c = c.with_columns(cos=pl.Series(rowdot(Q, P, qi, ri)), acos=pl.Series(rowdot(QA, PA, qi, ri)))
    del qi, ri
    t0 = TIMER("feat_cos", t0)
    c = c.with_columns(
        rank_q=pl.col("cos").rank("ordinal", descending=True).over("q").cast(pl.Int16),
        cos_gap=(pl.col("cos").max().over("q") - pl.col("cos")).cast(pl.Float32),
        q_ncand=pl.len().over("q").cast(pl.Int32),
        rank_r=pl.col("cos").rank("ordinal", descending=True).over("r").cast(pl.Int32),
        r_indeg=pl.len().over("r").cast(pl.Int32),
        cos_gap_r=(pl.col("cos").max().over("r") - pl.col("cos")).cast(pl.Float32),
    )
    # frequencies of name keys
    s1f = s1.group_by("nkey").len("n_s1")
    pf = pool.group_by("nkey").len("n_pool")
    qf = (s1.select("q", "nkey").join(s1f, on="nkey", how="left").join(pf, on="nkey", how="left")
          .select("q", q_s1freq=pl.col("n_s1").fill_null(0).cast(pl.Int32),
                  q_poolfreq=pl.col("n_pool").fill_null(0).cast(pl.Int32)))
    rf = (pool.select("r", "nkey").join(s1f, on="nkey", how="left").join(pf, on="nkey", how="left")
          .select("r", r_s1freq=pl.col("n_s1").fill_null(0).cast(pl.Int32),
                  r_poolfreq=pl.col("n_pool").fill_null(0).cast(pl.Int32)))
    c = c.join(qf, on="q", how="left").join(rf, on="r", how="left")
    TIMER("feat_context", t0)
    return c


def _cat3(a: pl.Expr, b: pl.Expr, empty_is_missing=True) -> pl.Expr:
    """0 = at least one missing, 1 = equal, 2 = conflict."""
    miss = a.is_null() | b.is_null()
    if empty_is_missing:
        miss = miss | (a == "") | (b == "")
    return pl.when(miss).then(0).when(a == b).then(1).otherwise(2).cast(pl.Int8)


def _jacc(a: str, b: str) -> pl.Expr:
    la = pl.col(a).str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    lb = pl.col(b).str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    inter = la.list.set_intersection(lb).list.len()
    uni = la.list.set_union(lb).list.len()
    return inter, uni


PAIR_S1 = ["name_latin", "nkey", "legal_form", "addr_clean", "addr_tokens", "house_number", "addr_numbers",
           "state_code", "city"]
PAIR_POOL = PAIR_S1 + ["src", "addr_empty", "name_is_domain", "name_is_handle", "name_script", "name_alt"]


def pair_features(c: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame, country_code: float,
                  chunk=2_000_000) -> pl.DataFrame:
    """Row-aligned string/structure features for candidate pairs c (must contain q, r)."""
    out = []
    str_cols = ["name_latin", "nkey", "legal_form", "addr_clean", "addr_tokens", "addr_numbers"]
    a_all = s1.select(PAIR_S1).with_columns(pl.col(str_cols).fill_null(""))
    b_all = pool.select(PAIR_POOL).with_columns(pl.col(str_cols).fill_null(""))
    for c0 in range(0, c.height, chunk):
        t0 = time.time()
        cc = c.slice(c0, chunk)
        qa = cc["q"].to_numpy().astype(np.int64)
        rb = cc["r"].to_numpy().astype(np.int64)
        A = a_all[qa]
        B = b_all[rb]
        x = pl.concat([A.rename({k: f"a_{k}" for k in A.columns}), B.rename({k: f"b_{k}" for k in B.columns})],
                      how="horizontal")
        na, nb = x["a_name_latin"].to_list(), x["b_name_latin"].to_list()
        feats = {
            "name_ratio": process.cpdist(na, nb, scorer=fuzz.ratio, workers=N_THREADS, dtype=np.float32),
            "name_pratio": process.cpdist(na, nb, scorer=fuzz.partial_ratio, workers=N_THREADS, dtype=np.float32),
            "name_tset": process.cpdist(na, nb, scorer=fuzz.token_set_ratio, workers=N_THREADS, dtype=np.float32),
            "name_tsort": process.cpdist(na, nb, scorer=fuzz.token_sort_ratio, workers=N_THREADS, dtype=np.float32),
            "name_jw": process.cpdist(na, nb, scorer=JaroWinkler.normalized_similarity, workers=N_THREADS,
                                      dtype=np.float32),
        }
        del na, nb
        aa, ab = x["a_addr_clean"].to_list(), x["b_addr_clean"].to_list()
        feats["addr_tset"] = process.cpdist(aa, ab, scorer=fuzz.token_set_ratio, workers=N_THREADS, dtype=np.float32)
        feats["addr_ratio"] = process.cpdist(aa, ab, scorer=fuzz.ratio, workers=N_THREADS, dtype=np.float32)
        del aa, ab
        t0 = TIMER("feat_rapidfuzz", t0)
        ti, tu = _jacc("a_addr_tokens", "b_addr_tokens")
        ni, nu = _jacc("a_addr_numbers", "b_addr_numbers")
        nti, ntu = _jacc("a_nkey", "b_nkey")
        f = x.select(
            nkey_eq=(pl.col("a_nkey") == pl.col("b_nkey")).cast(pl.Int8),
            name_tok_jacc=(nti / pl.max_horizontal(ntu, 1)).cast(pl.Float32),
            q_ntok=pl.col("a_nkey").str.count_matches(" ").cast(pl.Int16) + 1,
            r_ntok=pl.col("b_nkey").str.count_matches(" ").cast(pl.Int16) + 1,
            legal=pl.when((pl.col("a_legal_form") == "") & (pl.col("b_legal_form") == "")).then(0)
            .when((pl.col("a_legal_form") == "") | (pl.col("b_legal_form") == "")).then(1)
            .when(pl.col("a_legal_form") == pl.col("b_legal_form")).then(2).otherwise(3).cast(pl.Int8),
            addr_jacc=(ti / pl.max_horizontal(tu, 1)).cast(pl.Float32),
            addr_shared=ti.cast(pl.Int16),
            hn=_cat3(pl.col("a_house_number"), pl.col("b_house_number")),
            num_jacc=(ni / pl.max_horizontal(nu, 1)).cast(pl.Float32),
            num_shared=ni.cast(pl.Int16),
            num_extra=(nu - ni).cast(pl.Int16),
            state=_cat3(pl.col("a_state_code"), pl.col("b_state_code")),
            city=_cat3(pl.col("a_city"), pl.col("b_city")),
            r_addr_empty=pl.col("b_addr_empty").cast(pl.Int8),
            r_domain_handle=(pl.col("b_name_is_domain") | pl.col("b_name_is_handle")).cast(pl.Int8),
            r_nonlatin=(pl.col("b_name_script") != "latin").cast(pl.Int8),
            r_has_alt=pl.col("b_name_alt").is_not_null().cast(pl.Int8),
            src_s3=(pl.col("b_src") == "S3").cast(pl.Int8),
        )
        f = f.with_columns(**{k: pl.Series(v) for k, v in feats.items()},
                           ctry_code=pl.lit(country_code, pl.Float32))
        out.append(f)
        del x, A, B, feats
        TIMER("feat_polars", t0)
    return pl.concat(out)


FEATURE_GROUPS = {
    "name_sim": ["name_ratio", "name_pratio", "name_tset", "name_tsort", "name_jw", "cos", "nkey_eq",
                 "name_tok_jacc", "legal", "q_ntok", "r_ntok", "r_domain_handle", "r_nonlatin", "r_has_alt"],
    "addr_sim": ["addr_tset", "addr_ratio", "addr_jacc", "addr_shared", "acos", "state", "city", "r_addr_empty"],
    "numbers": ["hn", "num_jacc", "num_shared", "num_extra"],
    "frequency": ["q_s1freq", "q_poolfreq", "r_s1freq", "r_poolfreq"],
    "context": ["via_name", "via_addr", "via_tfidf", "via_atfidf", "rank_q", "cos_gap", "q_ncand", "rank_r",
                "r_indeg", "cos_gap_r", "src_s3", "ctry_code"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


# ======================================================================================================================
# Universe driver: block all queries, keep candidates of selected queries, add features (+ labels, or + predictions)
# ======================================================================================================================
def run_universe(tag: str, s1: pl.DataFrame, pool: pl.DataFrame, country_code: float, select_q: pl.DataFrame | None,
                 truth: pl.DataFrame | None, model=None, chunk_q: int = 150_000) -> dict:
    """Block ALL queries of the universe, then featurise the candidates of select_q (None = all queries).

    model=None : writes WORK/feat_{tag}.parquet (features + ids + y).
    model given: writes WORK/pred_{tag}.parquet (s1_id, rec_id, via_*, p[, y]) only, in query chunks (low memory).
    """
    info = {"tag": tag, "n_s1": s1.height, "n_pool": pool.height}
    t0 = time.time()
    Q, P = fit_tfidf(pool, s1)
    QA, PA = fit_tfidf_addr(pool, s1)
    t0 = TIMER("tfidf_fit", t0)
    c = block(s1, pool, Q, P, QA, PA)
    info["n_cand_all"] = c.height
    info["cand_per_query"] = c.height / s1.height
    log(f"[{tag}] s1={s1.height:,} pool={pool.height:,} cands={c.height:,} ({c.height / s1.height:.1f}/query)")
    c = context_features(c, s1, pool, Q, P, QA, PA)
    del Q, P, QA, PA
    gc.collect()
    if select_q is not None:
        c = c.join(select_q.select("q"), on="q", how="semi")
    info["n_cand_feat"] = c.height
    t0 = time.time()
    if model is None:
        pf = pair_features(c.select("q", "r"), s1, pool, country_code)
        c = pl.concat([c, pf], how="horizontal")
        del pf
        c = c.with_columns(s1_id=s1["entity_id"].gather(c["q"]), rec_id=pool["entity_id"].gather(c["r"]))
        if truth is not None:
            c = c.join(truth.select("s1_id", "rec_id").with_columns(y=pl.lit(1, pl.Int8)), on=["s1_id", "rec_id"],
                       how="left").with_columns(pl.col("y").fill_null(0))
        c.write_parquet(WORK / f"feat_{tag}.parquet")
    else:
        qs = c["q"].unique().sort()
        outs = []
        for c0 in range(0, len(qs), chunk_q):
            cc = c.join(qs.slice(c0, chunk_q).to_frame("q"), on="q", how="semi")
            pf = pair_features(cc.select("q", "r"), s1, pool, country_code)
            X = pl.concat([cc, pf], how="horizontal").select(FEATURES).to_numpy().astype(np.float32)
            t1 = time.time()
            pr = model.predict(X, num_threads=N_THREADS)
            TIMER("predict", t1)
            outs.append(cc.select("q", "r", "via_name", "via_addr", "via_tfidf", "via_atfidf")
                        .with_columns(p=pl.Series(pr)))
            del cc, pf, X
            gc.collect()
        c = pl.concat(outs)
        c = c.with_columns(s1_id=s1["entity_id"].gather(c["q"]), rec_id=pool["entity_id"].gather(c["r"]))
        if truth is not None:
            c = c.join(truth.select("s1_id", "rec_id").with_columns(y=pl.lit(1, pl.Int8)), on=["s1_id", "rec_id"],
                       how="left").with_columns(pl.col("y").fill_null(0))
        c.write_parquet(WORK / f"pred_{tag}.parquet")
    TIMER("features+write", t0)
    del c
    gc.collect()
    return info


# ======================================================================================================================
# 3. Model
# ======================================================================================================================
LGB_PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
                  num_threads=N_THREADS, verbose=-1, seed=0)


def train_lgb(df: pl.DataFrame, features: list[str], rounds: int = 600, early_stop: bool = True, seed: int = 0):
    """df: rows of training queries with `features`, y, s1_id. Early stopping on 5% held-out training queries."""
    import lightgbm as lgb
    params = dict(LGB_PARAMS, seed=seed)
    if early_stop:
        hold = df.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=seed)["s1_id"]
        hold = hold.to_frame("s1_id")
        tr, ho = df.join(hold, on="s1_id", how="anti"), df.join(hold, on="s1_id", how="semi")
        dtr = lgb.Dataset(tr.select(features).to_numpy().astype(np.float32), tr["y"].to_numpy(),
                          feature_name=features, free_raw_data=True)
        dh = lgb.Dataset(ho.select(features).to_numpy().astype(np.float32), ho["y"].to_numpy(), reference=dtr,
                         feature_name=features)
        del tr
        m = lgb.train(params, dtr, rounds, valid_sets=[dh],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    else:
        dtr = lgb.Dataset(df.select(features).to_numpy().astype(np.float32), df["y"].to_numpy(),
                          feature_name=features, free_raw_data=True)
        m = lgb.train(params, dtr, rounds)
    return m


def predict(m, df: pl.DataFrame, features: list[str], chunk=4_000_000) -> np.ndarray:
    out = []
    for c0 in range(0, df.height, chunk):
        X = df.slice(c0, chunk).select(features).to_numpy().astype(np.float32)
        out.append(m.predict(X, num_threads=N_THREADS))
    return np.concatenate(out) if out else np.zeros(0)


# ======================================================================================================================
# 4. Policies (vectorised grid over tau1 x tau2, every reported number re-computed with the exact scorer)
# ======================================================================================================================
GRID = np.round(np.arange(0.02, 0.9901, 0.01), 2)


def entity_arrays(pairs: pl.DataFrame, ents: pl.DataFrame) -> dict:
    """pairs: s1_id, p, y (candidates of evaluated entities). ents: s1_id, t (ALL evaluated entities)."""
    e = ents.select("s1_id", "t").with_row_index("e")
    x = (pairs.select("s1_id", "p", "y").join(e.select("s1_id", "e"), on="s1_id", how="inner")
         .sort(["e", "p"], descending=[False, True]).with_columns(rk=pl.int_range(pl.len()).over("e")))
    top = x.filter(pl.col("rk") == 0)
    ext = x.filter(pl.col("rk") > 0)
    n = e.height
    top1p = np.full(n, -1.0)
    top1y = np.zeros(n)
    top1p[top["e"].to_numpy()] = top["p"].to_numpy()
    top1y[top["e"].to_numpy()] = top["y"].to_numpy()
    return dict(n=n, t=e["t"].to_numpy().astype(np.float64), top1p=top1p, top1y=top1y,
                ext_e=ext["e"].to_numpy().astype(np.int64), ext_p=ext["p"].to_numpy(),
                ext_y=ext["y"].to_numpy().astype(np.float64))


def grid_f(a: dict, grid=GRID) -> np.ndarray:
    """F[i, j] = macro F0.5 with gate tau1=grid[i] on the top-1 score and extension tau2=grid[j] for ranks >= 2."""
    n, G = a["n"], len(grid)
    b = np.searchsorted(grid, a["ext_p"], side="right")  # ext included at tau2=grid[j] iff b >= j+1
    flat = a["ext_e"] * (G + 1) + b
    Mp = np.bincount(flat, minlength=n * (G + 1)).reshape(n, G + 1).astype(np.float32)
    Mk = np.bincount(flat, weights=a["ext_y"], minlength=n * (G + 1)).reshape(n, G + 1).astype(np.float32)
    cp = np.cumsum(Mp[:, ::-1], axis=1)[:, ::-1][:, 1:]  # cp[:, j] = sum_{b >= j+1}
    ck = np.cumsum(Mk[:, ::-1], axis=1)[:, ::-1][:, 1:]
    del Mp, Mk
    t = a["t"][:, None].astype(np.float32)
    R = np.where(t > 0, 5.0 * (a["top1y"][:, None].astype(np.float32) + ck) / (t + 4.0 * (1.0 + cp)), 0.0)
    del cp, ck
    bt = np.searchsorted(grid, a["top1p"], side="right")  # gated at tau1=grid[i] iff bt >= i+1
    OH = sp.csr_matrix((np.ones(n), (bt, np.arange(n))), shape=(G + 1, n))
    S = np.asarray(OH @ R.astype(np.float64))  # (G+1) x G
    gated = np.cumsum(S[::-1], axis=0)[::-1][1:]  # gated[i, j] = sum_{b >= i+1} S[b, j]
    sing = (a["t"] == 0)
    sing_by_b = np.bincount(bt, weights=sing.astype(float), minlength=G + 1)
    sing_clean = np.cumsum(sing_by_b)[:G]  # singletons with bt <= i (not gated) keep 1.0
    return (gated + sing_clean[:, None]) / n


def best_policies(F: np.ndarray, grid=GRID) -> dict:
    i, j = np.unravel_index(np.argmax(F), F.shape)
    d = np.diag(F)
    g = int(np.argmax(d))
    return dict(tau1=float(grid[i]), tau2=float(grid[j]), f_two_grid=float(F[i, j]), tau=float(grid[g]),
                f_global_grid=float(d[g]))


def apply_policy(pairs: pl.DataFrame, tau1: float, tau2: float) -> pl.DataFrame:
    """pairs: s1_id, rec_id, p -> predicted (s1_id, rec_id): top-1 if p >= tau1, then ranks >= 2 with p >= tau2."""
    x = pairs.select("s1_id", "rec_id", "p").sort(["s1_id", "p"], descending=[False, True]) \
        .with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
    gate = x.filter((pl.col("rk") == 0) & (pl.col("p") >= tau1)).select("s1_id")
    return (x.join(gate, on="s1_id", how="semi").filter((pl.col("rk") == 0) | (pl.col("p") >= tau2))
            .select("s1_id", "rec_id"))


def exact_score(pairs: pl.DataFrame, ents: pl.DataFrame, truth: pl.DataFrame, tau1: float, tau2: float):
    """Exact entity-level macro F0.5 (src/scorer.per_entity_f05) of the two-threshold policy."""
    pred = apply_policy(pairs, tau1, tau2)
    pe = per_entity_f05(pred, truth, ents.select("s1_id"))
    return float(pe["f"].mean()), pe


# ======================================================================================================================
# Stages (val mode)
# ======================================================================================================================
UNIV_COUNTRY = {"US_A": "US", "US_B": "US", "IN": "India"}
MIX = {"US": 0.45, "India": 0.55}
RESULTS_JSON = OUT / "03d_results.json"


def _load_results() -> dict:
    return json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else {}


def _save_results(upd: dict):
    r = _load_results()
    r.update(upd)
    RESULTS_JSON.write_text(json.dumps(r, indent=1, default=float))


def rule_pairs(s1q: pl.DataFrame, pool: pl.DataFrame) -> pl.DataFrame:
    """Rule-only baseline: records whose name_sorted AND addr_numbers equal the query's (normalizer columns)."""
    a = s1q.select(pl.col("entity_id").alias("s1_id"), "name_sorted", "addr_numbers").filter(pl.col("name_sorted") != "")
    b = pool.select(pl.col("entity_id").alias("rec_id"), "name_sorted", "addr_numbers")
    return a.join(b, on=["name_sorted", "addr_numbers"], how="inner").select("s1_id", "rec_id")


def stage_features(train_per_country: int = 200_000, seed: int = 0):
    from src.split import truth_pairs
    spl = load_split()
    infos = _load_results().get("feature_stage", {})
    for U in ("US_A", "US_B", "IN"):
        if (WORK / f"feat_{U}.parquet").exists():
            continue
        t0 = time.time()
        TIMER.t = {}
        s1, pool = load_train_universe((U,))
        su = spl.filter(pl.col("universe") == U)
        n_tr = train_per_country // (1 if U == "IN" else 2)
        tr_ids = su.filter(pl.col("role") == "train").select("s1_id").sort("s1_id").sample(n_tr, seed=seed)
        sel_ids = pl.concat([su.filter(pl.col("role") == "val").select("s1_id"), tr_ids])
        sel = s1.join(sel_ids.rename({"s1_id": "entity_id"}), on="entity_id", how="semi").select("q")
        info = run_universe(U, s1, pool, COUNTRY_CODE[UNIV_COUNTRY[U]], sel, truth_pairs(sel_ids))
        rule_pairs(s1.filter(pl.col("role") == "val"), pool).write_parquet(WORK / f"rule_{U}.parquet")
        info["n_train_queries"] = tr_ids.height
        info["seconds"] = time.time() - t0
        info["timings"] = dict(TIMER.t)
        infos[U] = info
        log(f"[{U}] feature stage {info['seconds']:.0f}s", {k: round(v) for k, v in TIMER.t.items()})
        _save_results({"feature_stage": infos})
        del s1, pool
        gc.collect()


def load_feats(role: str | None = None, sub: list[int] | None = None, columns=None) -> pl.DataFrame:
    spl = load_split().select("s1_id", "universe", "country", "role", "sub", "t")
    if role is not None:
        spl = spl.filter(pl.col("role") == role)
    if sub is not None:
        spl = spl.filter(pl.col("sub").is_in(sub))
    out = []
    for U in ("US_A", "US_B", "IN"):
        path = WORK / f"feat_{U}.parquet"
        names = pl.read_parquet_schema(path)
        ren = {"country": "ctry_code"} if "country" in names else {}  # early files named the model feature 'country'
        cols = None if columns is None else list(dict.fromkeys(
            "country" if (c == "ctry_code" and ren) else c for c in columns))
        f = pl.read_parquet(path, columns=cols).rename(ren)
        out.append(f.join(spl, on="s1_id", how="inner"))
    return pl.concat(out, how="vertical_relaxed")


def eval_ents(sub: list[int] | None = None) -> pl.DataFrame:
    spl = load_split().filter(pl.col("role") == "val")
    if sub is not None:
        spl = spl.filter(pl.col("sub").is_in(sub))
    return spl.select("s1_id", "universe", "country", "sub", "t")


def tune_and_score(pairs: pl.DataFrame, ents: pl.DataFrame, truth: pl.DataFrame, fixed: dict | None = None,
                   label: str = "") -> dict:
    """Per-country tuning (or fixed thresholds) + exact scores per country/universe + test-mix number + pooled tau."""
    res = {"label": label, "country": {}, "universe": {}}
    pe_all = []
    for ctry in ("US", "India"):
        e = ents.filter(pl.col("country") == ctry)
        pr = pairs.join(e.select("s1_id"), on="s1_id", how="semi")
        if fixed is None:
            F = grid_f(entity_arrays(pr, e))
            bp = best_policies(F)
        else:
            bp = dict(fixed[ctry])
        f2, pe2 = exact_score(pr, e, truth, bp["tau1"], bp["tau2"])
        f1, _ = exact_score(pr, e, truth, bp["tau"], bp["tau"])
        bp.update(f_two=f2, f_global=f1, n=e.height)
        res["country"][ctry] = bp
        pe_all.append(pe2.join(e.select("s1_id", "universe", "country"), on="s1_id"))
    pe = pl.concat(pe_all)
    for U in ("US_A", "US_B", "IN"):
        res["universe"][U] = float(pe.filter(pl.col("universe") == U)["f"].mean())
    res["mix_two"] = sum(MIX[c] * res["country"][c]["f_two"] for c in MIX)
    res["mix_global"] = sum(MIX[c] * res["country"][c]["f_global"] for c in MIX)
    if fixed is None:  # pooled US+India thresholds (used for France on test)
        Fp = grid_f(entity_arrays(pairs.join(ents.select("s1_id"), on="s1_id", how="semi"), ents))
        res["pooled"] = best_policies(Fp)
    res["_pe"] = pe
    return res


def _fmt(res: dict) -> str:
    c = res["country"]
    return (f"{res['label']}: US two={c['US']['f_two']:.4f} (t1={c['US']['tau1']}, t2={c['US']['tau2']}) "
            f"glob={c['US']['f_global']:.4f} (t={c['US']['tau']}) | IN two={c['India']['f_two']:.4f} "
            f"(t1={c['India']['tau1']}, t2={c['India']['tau2']}) glob={c['India']['f_global']:.4f} "
            f"(t={c['India']['tau']}) | US_A={res['universe']['US_A']:.4f} US_B={res['universe']['US_B']:.4f} "
            f"| mix two={res['mix_two']:.4f} glob={res['mix_global']:.4f}")


def _strip(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def stage_train(train_q_per_country: int | None = None, rounds: int = 2500):
    import lightgbm as lgb  # noqa: F401
    t0 = time.time()
    tr = load_feats(role="train", columns=FEATURES + ["s1_id", "y"])
    if train_q_per_country is not None:
        ids = tr.select("s1_id", "country").unique().sort("s1_id")
        keep = pl.concat([g.sample(min(g.height, train_q_per_country), seed=1)
                          for _, g in ids.group_by("country", maintain_order=True)])
        tr = tr.join(keep.select("s1_id"), on="s1_id", how="semi")
    log(f"train rows={tr.height:,} queries={tr['s1_id'].n_unique():,} pos_rate={tr['y'].mean():.4f}")
    m = train_lgb(tr, FEATURES, rounds=rounds, early_stop=True)
    m.save_model(str(WORK / "model_full.txt"))
    info = dict(train_rows=tr.height, train_queries=tr["s1_id"].n_unique(), best_iter=m.best_iteration,
                seconds=time.time() - t0)
    imp = pl.DataFrame({"feature": FEATURES, "gain": m.feature_importance("gain"),
                        "split": m.feature_importance("split")})
    grp = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    imp = imp.with_columns(group=pl.col("feature").replace_strict(grp), gain_share=pl.col("gain") / pl.col("gain").sum()) \
        .sort("gain", descending=True)
    imp.write_csv(OUT / "03d_importance_gain.csv")
    _save_results({"train": info})
    log(f"trained in {info['seconds']:.0f}s best_iter={m.best_iteration}")
    return m


def stage_predict_val(m=None):
    import lightgbm as lgb
    if m is None:
        m = lgb.Booster(model_file=str(WORK / "model_full.txt"))
    t0 = time.time()
    va = load_feats(role="val", columns=FEATURES + ["s1_id", "rec_id", "y"])
    p = predict(m, va, FEATURES)
    va.select("s1_id", "rec_id", "y", "universe", "country", "sub", "t", "via_name", "via_addr", "via_tfidf",
              "via_atfidf", "rank_q").with_columns(p=pl.Series(p)).write_parquet(WORK / "valpred.parquet")
    _save_results({"predict_val_seconds": time.time() - t0, "val_pairs": va.height})


def stage_policies():
    from src.split import truth_pairs
    vp = pl.read_parquet(WORK / "valpred.parquet")
    out = {}
    ents_all = eval_ents()
    truth = truth_pairs(ents_all.select("s1_id"))
    rows = []
    for name, sub in (("val_sub0", [0]), ("val_full", None)):
        t0 = time.time()
        e = eval_ents(sub)
        pr = vp.join(e.select("s1_id"), on="s1_id", how="semi")
        res = tune_and_score(pr, e, truth, label=name)
        log(_fmt(res))
        # blocking ceiling and hit-rate on this set (candidate pairs that are true)
        rr = pr.group_by("s1_id").agg(r=pl.col("y").sum(), n=pl.len())
        ce = e.join(rr, on="s1_id", how="left").with_columns(pl.col("r", "n").fill_null(0))
        for key, grp in (("universe", "universe"), ("country", "country")):
            for g, d in ce.group_by(grp):
                d_ns = d.filter(pl.col("t") > 0)
                rows.append(dict(set=name, level=key, group=g[0], n=d.height,
                                 singleton_rate=float((d["t"] == 0).mean()),
                                 pair_recall=float(d["r"].sum() / d["t"].sum()),
                                 entity_hit=float((d_ns["r"] > 0).mean()),
                                 f05_ceiling=float(d.select(pl.when(pl.col("t") == 0).then(1.0)
                                                             .when(pl.col("r") == 0).then(0.0)
                                                             .otherwise(5 * pl.col("r") / (pl.col("t") + 4 * pl.col("r")))
                                                             .mean()).item()),
                                 cands_per_entity=float(d["n"].mean())))
        # loss decomposition (two_tau, tuned) per universe and per country
        pe = res.pop("_pe")
        bd = pl.concat([breakdown(pe.select("s1_id", "t", "p", "k", "f"), pe.select("s1_id", "universe"))
                        .rename({"universe": "group"}),
                        breakdown(pe.select("s1_id", "t", "p", "k", "f"), pe.select("s1_id", "country"))
                        .rename({"country": "group"})]).with_columns(set=pl.lit(name))
        bd.write_csv(OUT / f"03d_breakdown_{name}.csv")
        # floors: empty and rule-only
        rule = pl.concat([pl.read_parquet(WORK / f"rule_{U}.parquet") for U in ("US_A", "US_B", "IN")])
        fl = {}
        for label, pred in (("empty", rule.head(0)), ("rule_only", rule)):
            pe_f = per_entity_f05(pred, truth, e.select("s1_id")).join(e.select("s1_id", "universe", "country"),
                                                                        on="s1_id")
            fl[label] = {**{u: float(pe_f.filter(pl.col("universe") == u)["f"].mean()) for u in UNIV_COUNTRY},
                         **{c: float(pe_f.filter(pl.col("country") == c)["f"].mean()) for c in MIX}}
            fl[label]["mix"] = sum(MIX[c] * fl[label][c] for c in MIX)
        # top-1 always (every entity with a candidate predicts its best)
        f_top1 = {}
        for c in MIX:
            ec = e.filter(pl.col("country") == c)
            f_top1[c] = exact_score(pr.join(ec.select("s1_id"), on="s1_id", how="semi"), ec, truth, 0.0, 1.01)[0]
        fl["top1_only"] = {**f_top1, "mix": sum(MIX[c] * f_top1[c] for c in MIX)}
        res["floors"] = fl
        res["seconds"] = time.time() - t0
        out[name] = res
        log(f"floors {name}: " + json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in fl.items()}))
    pl.DataFrame(rows).write_csv(OUT / "03d_blocking_val.csv")
    _save_results({"policies": out})
    return out


def stage_feature_priority(n_train_q: int = 100_000, rounds: int = 300):
    """Univariate AUC on val sub0 candidate pairs + group ablation (retrain on a subsample, re-tuned thresholds)."""
    from sklearn.metrics import roc_auc_score
    from src.split import truth_pairs
    va = load_feats(role="val", sub=[0], columns=FEATURES + ["s1_id", "rec_id", "y"])
    rows = []
    for c in ("US", "India"):
        d = va.filter(pl.col("country") == c)
        y = d["y"].to_numpy()
        for f in FEATURES:
            x = d[f].to_numpy().astype(np.float64)
            if np.nanstd(x) == 0:
                rows.append(dict(country=c, feature=f, auc=0.5))
                continue
            x = np.nan_to_num(x, nan=-1.0)
            rows.append(dict(country=c, feature=f, auc=float(roc_auc_score(y, x))))
    grp = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    auc = pl.DataFrame(rows).with_columns(auc_dir=(pl.col("auc") - 0.5).abs() + 0.5,
                                          group=pl.col("feature").replace_strict(grp))
    auc = auc.pivot(on="country", index=["feature", "group"], values=["auc", "auc_dir"]).sort("auc_dir_US",
                                                                                             descending=True)
    auc.write_csv(OUT / "03d_univariate_auc.csv")
    # ablation
    tr = load_feats(role="train", columns=FEATURES + ["s1_id", "y"])
    ids = tr.select("s1_id", "country").unique().sort("s1_id")
    keep = pl.concat([g.sample(min(g.height, n_train_q), seed=2) for _, g in ids.group_by("country",
                                                                                           maintain_order=True)])
    tr = tr.join(keep.select("s1_id"), on="s1_id", how="semi")
    e = eval_ents([0])
    truth = truth_pairs(e.select("s1_id"))
    abl = []
    for drop in [None] + list(FEATURE_GROUPS):
        t0 = time.time()
        feats = [f for f in FEATURES if drop is None or f not in FEATURE_GROUPS[drop]]
        m = train_lgb(tr, feats, rounds=rounds, early_stop=False, seed=0)
        pr = va.select("s1_id", "rec_id", "y").with_columns(p=pl.Series(predict(m, va, feats)))
        res = tune_and_score(pr, e, truth, label=f"drop_{drop}")
        res.pop("_pe")
        log(_fmt(res))
        abl.append(dict(dropped=str(drop), n_features=len(feats), US=res["country"]["US"]["f_two"],
                        India=res["country"]["India"]["f_two"], mix=res["mix_two"],
                        US_tau1=res["country"]["US"]["tau1"], US_tau2=res["country"]["US"]["tau2"],
                        IN_tau1=res["country"]["India"]["tau1"], IN_tau2=res["country"]["India"]["tau2"],
                        seconds=time.time() - t0))
    ab = pl.DataFrame(abl)
    base = ab.filter(pl.col("dropped") == "None").row(0, named=True)
    ab = ab.with_columns(d_US=pl.col("US") - base["US"], d_India=pl.col("India") - base["India"],
                         d_mix=pl.col("mix") - base["mix"])
    ab.write_csv(OUT / "03d_ablation.csv")
    _save_results({"ablation_train_rows": tr.height})


def stage_robust_threshold():
    """(a) tune on val sub {0,1}, apply to sub {2,3}; compare with thresholds re-tuned on {2,3}."""
    from src.split import truth_pairs
    vp = pl.read_parquet(WORK / "valpred.parquet")
    truth = truth_pairs(eval_ents().select("s1_id"))
    e01, e23 = eval_ents([0, 1]), eval_ents([2, 3])
    r01 = tune_and_score(vp.join(e01.select("s1_id"), on="s1_id", how="semi"), e01, truth, label="tuned_on_sub01")
    fixed = {c: {k: r01["country"][c][k] for k in ("tau1", "tau2", "tau")} for c in MIX}
    p23 = vp.join(e23.select("s1_id"), on="s1_id", how="semi")
    r23_fixed = tune_and_score(p23, e23, truth, fixed=fixed, label="sub23_with_sub01_thresholds")
    r23_opt = tune_and_score(p23, e23, truth, label="sub23_retuned")
    for r in (r01, r23_fixed, r23_opt):
        r.pop("_pe", None)
        log(_fmt(r))
    _save_results({"robust_threshold": {"tuned_sub01": _strip(r01), "sub23_fixed": _strip(r23_fixed),
                                        "sub23_retuned": _strip(r23_opt)}})


def stage_density(m=None):
    """(b) US val queries resolved against the FULL train-US pool (natural train density) instead of half universes."""
    import lightgbm as lgb
    from src.split import truth_pairs
    if m is None:
        m = lgb.Booster(model_file=str(WORK / "model_full.txt"))
    t0 = time.time()
    TIMER.t = {}
    if not (WORK / "pred_USfull.parquet").exists():
        s1, pool = load_train_universe(("US_A", "US_B"))
        sel = s1.filter(pl.col("role") == "val").select("q")
        ids = s1.filter(pl.col("role") == "val").select(pl.col("entity_id").alias("s1_id"))
        info = run_universe("USfull", s1, pool, COUNTRY_CODE["US"], sel, truth_pairs(ids), model=m)
        info["timings"] = dict(TIMER.t)
        _save_results({"density_run": info})
        del s1, pool
        gc.collect()
    pr = pl.read_parquet(WORK / "pred_USfull.parquet")
    e = eval_ents().filter(pl.col("country") == "US")
    truth = truth_pairs(e.select("s1_id"))
    pol = _load_results()["policies"]["val_full"]["country"]["US"]
    rr = pr.group_by("s1_id").agg(r=pl.col("y").sum(), n=pl.len())
    ce = e.join(rr, on="s1_id", how="left").with_columns(pl.col("r", "n").fill_null(0))
    ceil = float(ce.select(pl.when(pl.col("t") == 0).then(1.0).when(pl.col("r") == 0).then(0.0)
                           .otherwise(5 * pl.col("r") / (pl.col("t") + 4 * pl.col("r"))).mean()).item())
    f_fixed2, pe_fixed = exact_score(pr, e, truth, pol["tau1"], pol["tau2"])
    f_fixed1, _ = exact_score(pr, e, truth, pol["tau"], pol["tau"])
    F = grid_f(entity_arrays(pr, e))
    bp = best_policies(F)
    f_opt2, pe_opt = exact_score(pr, e, truth, bp["tau1"], bp["tau2"])
    f_opt1, _ = exact_score(pr, e, truth, bp["tau"], bp["tau"])
    bd = pl.concat([breakdown(pe_fixed).with_columns(policy=pl.lit("half-universe thresholds")),
                    breakdown(pe_opt).with_columns(policy=pl.lit("re-tuned at full density"))])
    bd.write_csv(OUT / "03d_density_breakdown.csv")
    per_u = {}
    for u in ("US_A", "US_B"):
        eu = e.filter(pl.col("universe") == u).select("s1_id")
        per_u[u] = float(pe_fixed.join(eu, on="s1_id", how="semi")["f"].mean())
    d = dict(cands_per_entity=float(ce["n"].mean()), pair_recall=float(ce["r"].sum() / ce["t"].sum()),
             f05_ceiling=ceil, half_thresholds=pol, f_two_fixed=f_fixed2, f_global_fixed=f_fixed1,
             retuned=bp, f_two_retuned=f_opt2, f_global_retuned=f_opt1, per_universe_fixed=per_u,
             seconds=time.time() - t0)
    log("density:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}))
    _save_results({"density": d})


# ======================================================================================================================
# Test mode
# ======================================================================================================================
def stage_test(m=None):
    import lightgbm as lgb
    if m is None:
        m = lgb.Booster(model_file=str(WORK / "model_full.txt"))
    pol = _load_results()["policies"]["val_full"]
    # country is an open set: countries with labels use their own tuned thresholds, every other label present in
    # test (e.g. France) uses the thresholds tuned on pooled labelled countries, and a missing country code.
    thr = {c: pol["country"][c] for c in pol["country"]}
    countries = pl.read_parquet(CACHE / "test_s1.parquet", columns=["country"])["country"].unique().sort().to_list()
    info = {}
    preds, cands = [], []
    for ctry in countries:
        t0 = time.time()
        TIMER.t = {}
        if not (WORK / f"pred_test_{ctry}.parquet").exists():
            s1, pool = load_test_country(ctry)
            info[ctry] = run_universe(f"test_{ctry}", s1, pool, COUNTRY_CODE.get(ctry, float("nan")), None, None, model=m)
            del s1, pool
            gc.collect()
        pr = pl.read_parquet(WORK / f"pred_test_{ctry}.parquet", columns=["s1_id", "rec_id", "p"])
        t = thr.get(ctry, pol["pooled"])
        pred = apply_policy(pr, t["tau1"], t["tau2"])
        preds.append(pred)
        cands.append(pr.select("s1_id", "rec_id"))
        info.setdefault(ctry, {})
        info[ctry].update(tau1=t["tau1"], tau2=t["tau2"], seconds=time.time() - t0, timings=dict(TIMER.t))
        del pr
    pred = pl.concat(preds)
    cand = pl.concat(cands)
    s1_all = pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "country", "row_idx"]).sort("row_idx")
    outdir = ROOT / "output"
    outdir.mkdir(exist_ok=True)

    def _write(pairs, col, path):
        g = pairs.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(",").alias(col))
        df = s1_all.select(pl.col("entity_id").alias("source1_entity_id")).join(
            g.rename({"s1_id": "source1_entity_id"}), on="source1_entity_id", how="left", maintain_order="left") \
            .with_columns(pl.col(col).fill_null(""))
        df.write_csv(path, separator="\t", quote_style="never")
        return df

    mdf = _write(pred, "matched_entity_ids", outdir / "matching_results.tsv")
    _write(cand, "candidate_entity_ids", outdir / "candidate_pairs.tsv")
    prof = (s1_all.select(pl.col("entity_id").alias("s1_id"), "country")
            .join(pred.group_by("s1_id").len("n_pred"), on="s1_id", how="left")
            .join(cand.group_by("s1_id").len("n_cand"), on="s1_id", how="left")
            .with_columns(pl.col("n_pred", "n_cand").fill_null(0))
            .group_by("country").agg(n=pl.len(), share_empty=(pl.col("n_pred") == 0).mean(),
                                     preds_per_entity=pl.col("n_pred").mean(),
                                     preds_per_nonempty=pl.col("n_pred").filter(pl.col("n_pred") > 0).mean(),
                                     cands_per_entity=pl.col("n_cand").mean(),
                                     no_cand=(pl.col("n_cand") == 0).mean()).sort("country"))
    prof.write_csv(OUT / "03d_test_profile.csv")
    log(str(prof))
    _save_results({"test": {"info": info, "profile": prof.to_dicts(), "rows": mdf.height}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], required=True)
    ap.add_argument("--stages", default="features,train,predict,policies,priority,robust,density")
    ap.add_argument("--train-per-country", type=int, default=200_000)
    a = ap.parse_args()
    t_all = time.time()
    stages = a.stages.split(",")
    timings = _load_results().get("stage_seconds", {})
    m = None
    if a.mode == "val":
        for st in stages:
            t0 = time.time()
            if st == "features":
                stage_features(a.train_per_country)
            elif st == "train":
                m = stage_train()
            elif st == "predict":
                stage_predict_val(m)
            elif st == "policies":
                stage_policies()
            elif st == "priority":
                stage_feature_priority()
            elif st == "robust":
                stage_robust_threshold()
            elif st == "density":
                stage_density(m)
            timings[st] = time.time() - t0
            _save_results({"stage_seconds": timings})
            log(f"== stage {st} done in {timings[st]:.0f}s")
    else:
        t0 = time.time()
        stage_test()
        timings["test"] = time.time() - t0
        _save_results({"stage_seconds": timings})
    log(f"total {time.time() - t_all:.0f}s")
    with open(OUT / f"03d_run_{a.mode}.log", "a", encoding="utf-8") as fh:
        fh.write("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
