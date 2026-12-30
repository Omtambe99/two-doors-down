"""Candidate generation (blocking) for S1 -> S2/S3 entity resolution.  Study + decision: eda_outputs/03c_blocking.md

DECISION (DEFAULT_CONFIG, measured on val&sub0 with the exact scorer):
    M5 name+address char-3gram TF-IDF, top-25 inside the query's state (+ top-10 among empty-address records)
  + M6 word-token summed-IDF (df cap 50K), top-25 over the country
  + M4 address char-3gram TF-IDF, top-10 inside the state
  + M2 exact house number + street core + state (blocks > 50 dropped)
  + null-hub filter;  India names re-transliterated with src/translit.py (improve_name_latin) - mandatory.
  ~53 (US) / ~58 (India) / ~55 (France, test) candidates per S1; F0.5 ceiling 0.9984 US / 0.9963 India,
  entity hit-rate 0.9996 / 0.9993.  SMALL_CONFIG: ~24-28 candidates, ceiling 0.9978 / 0.9949.

Test-time use (one call per country, never across countries):
    import os; os.environ["POLARS_MAX_THREADS"] = "12"
    from src.blocking import block_entities
    cands = block_entities(s1_norm, pool_norm, pool_raw)   # s1_id, rec_id, methods, s_<method>, rk_<method>
  s1_norm/pool_norm = rows of data_cache/norm_test_s1 / norm_test_s2+s3 for the country; pool_raw = the raw
  rows (entity_id, business_name, business_address, country) - only India's Indic-name records are read.
  India (810K queries) needs ~35 min and >12 GB: run it in 2 query chunks of ~400K (index rebuild ~90 s each).

Lower-level API (validation): frames with int32 `q` (queries) / `r` (pool) ids + normalized columns:
    improve_name_latin(norm, raw) -> add_keys(df) -> generate_candidates(q, p, config) -> (q, r, methods, s_*, rk_*)
Single methods: exact_block (M1/M2/M7), tfidf_topk (M3/M4/M5, optional state partition), token_idf_topk (M6).
    M1  name_exact      exact `name_key` join (sorted tokens of the improved name_latin), blocks > cap refined by
                        state then dropped
    M2  addr_exact      exact house_number + street core token (+ block_state)
    M3  tfidf name      char 3-gram (word-bounded) TF-IDF cosine top-K on name_latin
    M4  tfidf address   char 3-gram TF-IDF cosine top-K on address tokens + state code
    M5  tfidf name+addr weighted concatenation of M3/M4 vectors: score = w*cos_name + (1-w)*cos_addr
    M6  token_idf       word tokens (name + address) inverted index, score = summed IDF, stop-token df cap
    M7  phonetic        exact key on sorted consonant skeletons of the name tokens
Top-K methods are partitioned by `block_state` (state_code with tg->ap, dc->wa merged): 35-60x faster than a
country-wide search and more accurate (generic names are spread over states).

Threads: set POLARS_MAX_THREADS before importing polars; sparse_dot_topn uses BLOCKING_THREADS (default 12).
Dependencies: polars, numpy, scipy, sparse_dot_topn (Apache-2.0); src/normalize.py + src/translit.py for India.
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from sparse_dot_topn import sp_matmul_topn

N_THREADS = int(os.environ.get("BLOCKING_THREADS", "12"))

# street-type / direction / unit words that are never a street *core* token
_STREET_WORDS = {
    "st", "ave", "rd", "dr", "ln", "ct", "blvd", "cir", "pl", "hwy", "pkwy", "ter", "trl", "way", "sq", "aly", "rte",
    "expy", "fwy", "xing", "plz", "rdg", "cross", "main", "n", "s", "e", "w", "ne", "nw", "se", "sw", "unit", "apt",
    "ste", "fl", "rm", "bldg", "no", "nr", "opp", "flat", "shop", "plot", "floor", "road", "street", "lane", "sec",
    "rue", "av", "bd", "all", "imp", "che", "quai", "crs", "fbg", "res", "saint", "b", "bis", "de", "du", "des", "la",
    "le", "les", "the", "of", "and", "cnty", "pt", "ctr", "mt", "ft", "hts", "vlg", "sta", "box", "pmb", "po",
}


# ----------------------------------------------------------------------------------------------------------------
# derived keys
# ----------------------------------------------------------------------------------------------------------------
def street_core_expr() -> pl.Expr:
    """Street core token: in the first address component that contains a number, the first token AFTER the first
    numeric token that has >=2 chars and is not a street type/direction/unit word ("105 elm st" -> "elm",
    "5411 59 ave" -> "59", "19 1 2 stardust trl" -> "stardust").  Fallback: first alphabetic token (>=3 letters,
    not a street word) of the whole address."""
    words = list(_STREET_WORDS)
    comps = pl.col("addr_clean").fill_null("").str.split(", ")
    with_num = comps.list.eval(pl.element().filter(pl.element().str.contains(r"\d"))).list.first()
    after = (with_num.fill_null("").str.split(" ")
             .list.eval(pl.element().slice(pl.element().str.contains(r"^\d+$").arg_max() + 1))
             .list.eval(pl.element().filter((pl.element().str.len_chars() >= 2) & ~pl.element().is_in(words)))
             .list.first())
    fallback = (pl.col("addr_clean").fill_null("").str.replace_all(",", " ").str.split(" ")
                .list.eval(pl.element().filter(pl.element().str.contains(r"^[^\d\s]{3,}$")
                                               & ~pl.element().is_in(words)))
                .list.first())
    return pl.coalesce(after, fallback).alias("street_core")


def _collapse(e: pl.Expr) -> pl.Expr:
    for ch in "bcdfgjklmnpqrstvxz":  # (Rust regex has no backreferences)
        e = e.str.replace_all(ch + "{2,}", ch)
    return e


def skeleton_expr(col: str = "name_latin") -> pl.Expr:
    """Consonant skeleton of every token (drop vowels/h/w/y after the first letter, collapse repeats), sorted."""
    tok = (pl.element().str.slice(0, 1)
           + _collapse(pl.element().str.slice(1).str.replace_all(r"[aeiouhwy]", "")))
    return (pl.col(col).fill_null("").str.split(" ")
            .list.eval(pl.element().filter(pl.element() != ""))
            .list.eval(tok).list.unique().list.sort().list.join(" ").alias("name_skel"))


def improve_name_latin(norm: pl.DataFrame, raw: pl.DataFrame | None = None) -> pl.DataFrame:
    """India name fix used by every name-based method (measured in 03c: Indic true pairs name equality 3.4% -> 95%).

    1. rows with name_script != 'latin': re-run src/normalize.normalize_records(what='names') on the RAW name with
       the src/translit.py hook (learned Indic token dictionary; normalize's default ITRANS hook gives
       'adity propartij' for 'aditya properties').  `raw` = (entity_id, business_name, business_address, country)
       rows of the same records (only the Indic ones are needed); skipped when raw is None.
    2. India rows (both S1 and S2/S3 sides): translit's symmetric Latin canonicalisation per token
       (jay->jai, shiv->shiva, laxmi->lakshmi, sree->shree ...).
    Returns `norm` with name_latin replaced and a new `name_key` column (sorted unique name_latin tokens, the M1 key).
    """
    from src import translit as T
    from src.normalize import normalize_records

    if raw is not None and "name_script" in norm.columns:
        ind = norm.filter(pl.col("name_script") != "latin").select("entity_id")
        if ind.height:
            r = raw.join(ind, on="entity_id", how="semi")
            nn = normalize_records(r, what="names", translit=lambda toks: [T.to_latin(t) for t in toks])
            norm = (norm.join(nn.select("entity_id", pl.col("name_latin").alias("_nl")), on="entity_id", how="left")
                    .with_columns(name_latin=pl.coalesce("_nl", "name_latin")).drop("_nl"))
    is_in = pl.col("country") == "India"
    toks = (norm.filter(is_in).select(pl.col("name_latin").fill_null("").str.split(" ").explode().unique())
            .to_series().drop_nulls().to_list())
    canon = {t: T.to_latin(t) for t in toks if t}
    canon = {k: v for k, v in canon.items() if v != k}
    if canon:
        mapped = (pl.col("name_latin").fill_null("").str.split(" ")
                  .list.eval(pl.element().replace(canon)).list.join(" "))
        norm = norm.with_columns(name_latin=pl.when(is_in).then(mapped).otherwise(pl.col("name_latin")))
    return norm.with_columns(
        name_key=pl.col("name_latin").fill_null("").str.split(" ")
        .list.eval(pl.element().filter(pl.element() != "")).list.unique().list.sort().list.join(" "))


# state codes that the sources use interchangeably for the same place (measured on val true pairs whose states
# differ: India 1,815 of 1,828 are S1 'tg' vs record 'ap' (Hyderabad etc.); US 120 of 155 are 'wa' <-> 'dc'
# ("Washington, DC" parsed as either)).  Partitions / exact keys use block_state instead of state_code.
STATE_MERGE = {"tg": "ap", "dc": "wa"}


def add_keys(df: pl.DataFrame) -> pl.DataFrame:
    """Adds street_core, name_skel, addr_text (address tokens + state code), block_state and name_key (if missing)."""
    out = df.with_columns(
        street_core_expr(),
        skeleton_expr(),
        pl.col("state_code").replace(STATE_MERGE).alias("block_state"),
        pl.concat_str([pl.col("addr_tokens").fill_null(""), pl.col("state_code").replace(STATE_MERGE).fill_null("")],
                      separator=" ").str.strip_chars().alias("addr_text"),
    )
    if "name_key" not in out.columns:
        out = out.with_columns(
            name_key=pl.col("name_latin").fill_null("").str.split(" ")
            .list.eval(pl.element().filter(pl.element() != "")).list.unique().list.sort().list.join(" "))
    return out


# ----------------------------------------------------------------------------------------------------------------
# exact-key blocking
# ----------------------------------------------------------------------------------------------------------------
def exact_block(queries: pl.DataFrame, pool: pl.DataFrame, keys: list[str], cap: int | None = None,
                refine: list[str] | None = None) -> pl.DataFrame:
    """Join on `keys` (all non-null, non-empty). Blocks with more than `cap` pool records are re-joined on
    keys+refine (if given) and dropped if still larger than `cap`.  Returns q, r, score(=1/block size), bsize."""
    def _nonempty(df, ks):
        f = pl.lit(True)
        for k in ks:
            f = f & pl.col(k).is_not_null() & (pl.col(k).cast(pl.Utf8) != "")
        return df.filter(f)

    def _join(ks):
        p = _nonempty(pool.select("r", *ks), ks)
        size = p.group_by(ks).len("bsize")
        qq = _nonempty(queries.select("q", *ks), ks).join(size, on=ks, how="inner")
        return qq, p

    qq, p = _join(keys)
    if cap is not None:
        big = qq.filter(pl.col("bsize") > cap).select("q")
        qq = qq.filter(pl.col("bsize") <= cap)
    out = qq.join(p, on=keys, how="inner").select("q", "r", "bsize")
    if cap is not None and refine and big.height:
        ks2 = keys + refine
        qq2, p2 = _join(ks2)
        qq2 = qq2.join(big, on="q", how="semi").filter(pl.col("bsize") <= cap)
        out = pl.concat([out, qq2.join(p2, on=ks2, how="inner").select("q", "r", "bsize")])
    return out.with_columns(score=(1.0 / pl.col("bsize")).cast(pl.Float32), q=pl.col("q").cast(pl.Int32),
                            r=pl.col("r").cast(pl.Int32))


def block_sizes(queries: pl.DataFrame, pool: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Pool block size per query for an exact key (0 when no block / null key)."""
    p = pool.select(keys).drop_nulls()
    size = p.filter(pl.all_horizontal([pl.col(k).cast(pl.Utf8) != "" for k in keys])).group_by(keys).len("bsize")
    return (queries.select("q", *keys).join(size, on=keys, how="left")
            .select("q", pl.col("bsize").fill_null(0)))


# ----------------------------------------------------------------------------------------------------------------
# sparse vectorizers (polars-based, multi-threaded; ~30x faster than sklearn's Python analyzers)
# ----------------------------------------------------------------------------------------------------------------
def _grams(texts: pl.Series, analyzer: str, n: int = 3, prefix: str = "") -> pl.DataFrame:
    """(row:int32, h:uint64) one row per gram occurrence.  analyzer: 'char_wb' (grams inside space-padded words)
    or 'word' (whitespace tokens)."""
    df = pl.DataFrame({"s": texts.fill_null("")}).with_row_index("row")
    w = (df.with_columns(pl.col("s").str.split(" ")).explode("s", empty_as_null=True)
         .filter(pl.col("s").is_not_null() & (pl.col("s") != "")))
    if analyzer == "word":
        g = w.select("row", (pl.lit(prefix) + pl.col("s")).hash(seed=7).alias("h")).unique()
    elif analyzer == "char_wb":
        w = w.with_columns(s=pl.lit(" ") + pl.col("s") + pl.lit(" "))
        w = w.with_columns(off=pl.int_ranges(0, pl.max_horizontal(pl.col("s").str.len_chars() - n + 1, 1)))
        w = w.explode("off", empty_as_null=True)
        g = w.select("row", (pl.lit(prefix) + pl.col("s").str.slice(pl.col("off"), n)).hash(seed=7).alias("h"))
    else:
        raise ValueError(analyzer)
    return g.with_columns(pl.col("row").cast(pl.Int32))


class SparseIndex:
    """TF-IDF (or IDF-sum) index over a pool text column; transform() queries into the same space."""

    def __init__(self, analyzer="char_wb", n=3, sublinear=True, weighting="tfidf", max_df: int | None = None,
                 chunk=1_000_000):
        self.analyzer, self.n, self.sublinear, self.weighting, self.max_df, self.chunk = (
            analyzer, n, sublinear, weighting, max_df, chunk)

    def _counts(self, texts: pl.Series, fit: bool):
        """Count matrix, built chunk by chunk (peak memory ~ one chunk of grams + the final CSR)."""
        if fit:  # pass 1: vocabulary = sorted unique gram hashes
            hs = [_grams(texts.slice(s, self.chunk), self.analyzer, self.n)["h"].unique()
                  for s in range(0, len(texts), self.chunk)]
            self.vocab_h = np.sort(pl.concat(hs).unique().to_numpy())
            del hs
        nv = len(self.vocab_h)
        blocks = []
        for s in range(0, len(texts), self.chunk):
            part = texts.slice(s, self.chunk)
            g = _grams(part, self.analyzer, self.n)
            h = g["h"].to_numpy()
            col = np.searchsorted(self.vocab_h, h)
            col[col >= nv] = 0
            ok = self.vocab_h[col] == h
            row = g["row"].to_numpy()[ok]
            del g, h
            m = sp.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col[ok].astype(np.int32))),
                              shape=(len(part), nv))
            m.sum_duplicates()
            blocks.append(m)
            del row, col, ok
        return sp.vstack(blocks, format="csr") if len(blocks) > 1 else blocks[0]

    def _weight(self, m: sp.csr_matrix, query: bool) -> sp.csr_matrix:
        if self.weighting == "tfidf":
            if self.sublinear:
                np.log(m.data, out=m.data)
                m.data += 1.0
            m.data *= self.idf[m.indices]
            if query and self.max_df is not None:
                m.data[self.df[m.indices] > self.max_df] = 0.0
            norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
            norms[norms == 0] = 1.0
            m = sp.diags((1.0 / norms).astype(np.float32)) @ m
        elif self.weighting == "idfsum":  # pool rows carry idf, query rows are binary: score = sum idf shared
            m.data[:] = 1.0 if query else self.idf[m.indices]
            if self.max_df is not None:
                m.data[self.df[m.indices] > self.max_df] = 0.0
        m.eliminate_zeros()
        return m.astype(np.float32).tocsr()

    def fit(self, texts: pl.Series) -> "SparseIndex":
        m = self._counts(texts, fit=True)
        self.n_docs = m.shape[0]
        self.df = np.bincount(m.indices, minlength=m.shape[1]).astype(np.int64)
        if self.weighting == "tfidf":
            self.idf = (np.log((1 + self.n_docs) / (1 + self.df)) + 1).astype(np.float32)
        else:
            self.idf = np.log(self.n_docs / np.maximum(self.df, 1)).astype(np.float32)
        self.P = self._weight(m, query=False)
        return self

    def transform(self, texts: pl.Series) -> sp.csr_matrix:
        return self._weight(self._counts(texts, fit=False), query=True)


def topk(Q: sp.csr_matrix, P: sp.csr_matrix, k: int, n_threads: int = N_THREADS, q_ids=None, r_ids=None,
         PT: sp.csr_matrix | None = None, qchunk: int = 100_000, threshold: float | None = None) -> pl.DataFrame:
    """Top-k pool rows per query row by dot product.  Returns q, r, score, rank (1 = best)."""
    if PT is None:
        PT = P.T.tocsr()
    out = []
    q_ids = None if q_ids is None else np.asarray(q_ids)
    r_ids = None if r_ids is None else np.asarray(r_ids)
    for s in range(0, Q.shape[0], qchunk):
        C = sp_matmul_topn(Q[s:s + qchunk], PT, top_n=k, threshold=threshold, sort=True, n_threads=n_threads)
        cnt = np.diff(C.indptr)
        rows = np.repeat(np.arange(C.shape[0], dtype=np.int64), cnt) + s
        rank = (np.arange(C.nnz) - np.repeat(C.indptr[:-1], cnt) + 1).astype(np.int16)
        cols = C.indices.astype(np.int64)
        out.append(pl.DataFrame({
            "q": (rows if q_ids is None else q_ids[rows]).astype(np.int32),
            "r": (cols if r_ids is None else r_ids[cols]).astype(np.int32),
            "score": C.data.astype(np.float32), "rank": rank}))
    if not out:
        return pl.DataFrame(schema={"q": pl.Int32, "r": pl.Int32, "score": pl.Float32, "rank": pl.Int16})
    return pl.concat(out).filter(pl.col("score") > 0)


def _hstack_weighted(mats, weights):
    return sp.hstack([m * np.float32(np.sqrt(w)) for m, w in zip(mats, weights)], format="csr")


def build_text_matrices(queries: pl.DataFrame, pool: pl.DataFrame, field: str, max_df: int | None = None,
                        analyzer: str = "char_wb", weighting: str = "tfidf"):
    """field: 'name' (name_latin) or 'addr' (addr_text = address tokens + state code).  Returns P, Q, index."""
    col = {"name": "name_latin", "addr": "addr_text"}[field]
    idx = SparseIndex(analyzer=analyzer, weighting=weighting, max_df=max_df).fit(pool[col])
    return idx.P, idx.transform(queries[col]), idx


def prune_query(Q: sp.csr_matrix, df: np.ndarray, max_df: int | None) -> sp.csr_matrix:
    """Drop query grams whose pool document frequency exceeds max_df (speed knob; pool vectors are untouched)."""
    if max_df is None:
        return Q
    Q = Q.copy()
    Q.data[df[Q.indices] > max_df] = 0
    Q.eliminate_zeros()
    return Q


def tfidf_topk(queries: pl.DataFrame, pool: pl.DataFrame, k: int, fields=("name",), weights=(1.0,),
               max_df: int | dict | None = None, partition: str | None = None, k_null: int = 0,
               mats: dict | None = None) -> pl.DataFrame:
    """Cosine top-k on (weighted concatenation of) char 3-gram TF-IDF vectors (score = sum_f w_f * cos_f).
    partition: optional column (e.g. 'block_state'): top-k inside each value; pool rows with a null partition
    value (= empty addresses) form an extra partition searched by every query with k_null (0 = skip), ranked
    10001..; queries with a null partition value search the whole pool.
    max_df: query-side stop-gram pruning (int for all fields or {field: int}).
    `mats` caches {field: (P, Q, df)} between calls (fit once per field)."""
    Ps, Qs = [], []
    for f in fields:
        if mats is not None and f in mats:
            P, Q, df = mats[f]
        else:
            P, Q, idx = build_text_matrices(queries, pool, f)
            df = idx.df
            if mats is not None:
                mats[f] = (P, Q, df)
        md = max_df.get(f) if isinstance(max_df, dict) else max_df
        Ps.append(P)
        Qs.append(prune_query(Q, df, md))
    if len(fields) == 1:
        P, Q = Ps[0], Qs[0]
    else:
        P, Q = _hstack_weighted(Ps, weights), _hstack_weighted(Qs, weights)
    q_ids, r_ids = queries["q"].to_numpy(), pool["r"].to_numpy()
    if partition is None:
        return topk(Q, P, k, q_ids=q_ids, r_ids=r_ids)
    out = []
    qpart = queries[partition].to_numpy()
    ppart = pool[partition].to_numpy()
    p_null = np.flatnonzero(pd_isnull(ppart))
    q_null = np.flatnonzero(pd_isnull(qpart))
    groups = pl.DataFrame({"v": qpart}).with_row_index("i").drop_nulls().group_by("v").agg("i")
    pgroups = dict(pl.DataFrame({"v": ppart}).with_row_index("i").drop_nulls().group_by("v").agg("i").iter_rows())
    for v, qi in groups.iter_rows():
        pi = pgroups.get(v)
        if pi is None:
            continue
        qi, pi = np.asarray(qi), np.asarray(pi)
        out.append(topk(Q[qi], P[pi], k, q_ids=q_ids[qi], r_ids=r_ids[pi]))
    if len(q_null):
        out.append(topk(Q[q_null], P, k, q_ids=q_ids[q_null], r_ids=r_ids))
    if k_null and len(p_null):
        out.append(topk(Q, P[p_null], k_null, q_ids=q_ids, r_ids=r_ids[p_null]).with_columns(
            rank=pl.col("rank") + 10_000))  # null-partition hits ranked after in-partition hits
    return pl.concat(out)


def pd_isnull(a: np.ndarray) -> np.ndarray:
    return np.array([x is None for x in a], dtype=bool) if a.dtype == object else np.zeros(len(a), dtype=bool)


def token_idf_topk(queries: pl.DataFrame, pool: pl.DataFrame, k: int, df_cap: int = 50_000,
                   use_addr: bool = True) -> pl.DataFrame:
    """M6: inverted index over word tokens (name tokens 'n:' + address tokens 'a:'); score = sum of IDF of the
    shared tokens; tokens with pool document frequency > df_cap are stop tokens (ignored)."""
    def _text(df):
        e = pl.col("name_latin").fill_null("").str.split(" ").list.eval(pl.lit("n") + pl.element())
        if use_addr:
            e = e.list.concat(pl.col("addr_tokens").fill_null("").str.split(" ").list.eval(pl.lit("a") + pl.element()))
        return df.select(e.list.eval(pl.element().filter(pl.element().str.len_chars() > 1)).list.join(" "))[:, 0]
    idx = SparseIndex(analyzer="word", weighting="idfsum", max_df=df_cap).fit(_text(pool))
    Q = idx.transform(_text(queries))
    return topk(Q, idx.P, k, q_ids=queries["q"].to_numpy(), r_ids=pool["r"].to_numpy())


# ----------------------------------------------------------------------------------------------------------------
# the chosen union (decision: eda_outputs/03c_blocking.md)
# ----------------------------------------------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # M5: name+address char-3gram cosine, top-25 inside the query's state + top-10 among empty-address records
    "tfidf_name_addr": {"k": 25, "k_null": 10, "w_name": 0.5},
    # M6: word-token summed-IDF, top-25 over the whole country (catches cross-state / cross-field matches)
    "token_idf": {"k": 25, "df_cap": 50_000},
    # M4: address-only cosine, top-10 inside the state (brand-replaced names); stop grams df>200K pruned (speed)
    "tfidf_addr": {"k": 10, "max_df": 200_000},
    # M2: exact house number + street core + state, blocks > 50 dropped
    "addr_exact": {"keys": ["house_number", "street_core", "block_state"], "cap": 50},
}
SMALL_CONFIG = {  # cheaper fallback; -0.0010 ceiling vs DEFAULT (03c_final_ablation.csv, 'small')
    "tfidf_name_addr": {"k": 10, "k_null": 5, "w_name": 0.5},
    "token_idf": {"k": 10, "df_cap": 50_000},
    "tfidf_addr": {"k": 10, "max_df": 200_000},
    "addr_exact": {"keys": ["house_number", "street_core", "block_state"], "cap": 50},
}
METHOD_BITS = {m: 1 << i for i, m in enumerate(
    ["name_exact", "addr_exact", "tfidf_name", "tfidf_name_state", "tfidf_addr", "tfidf_name_addr", "token_idf",
     "phonetic"])}


def run_method(name: str, cfg: dict, queries: pl.DataFrame, pool: pl.DataFrame, mats: dict) -> pl.DataFrame:
    if name == "name_exact":      # M1
        return exact_block(queries, pool, ["name_key"], cap=cfg.get("cap"), refine=cfg.get("refine"))
    if name == "addr_exact":      # M2
        return exact_block(queries, pool, cfg["keys"], cap=cfg.get("cap"), refine=cfg.get("refine"))
    if name == "phonetic":        # M7
        return exact_block(queries, pool, cfg.get("keys", ["name_skel"]), cap=cfg.get("cap"),
                           refine=cfg.get("refine", ["block_state"]))
    if name == "tfidf_name":      # M3 global (slow: ~10 ms/query at 4M records - not recommended)
        return tfidf_topk(queries, pool, cfg["k"], ("name",), max_df=cfg.get("max_df"), mats=mats)
    if name == "tfidf_name_state":  # M3 state-partitioned
        return tfidf_topk(queries, pool, cfg["k"], ("name",), max_df=cfg.get("max_df"), partition="block_state",
                          k_null=cfg.get("k_null", 0), mats=mats)
    if name == "tfidf_addr":      # M4 state-partitioned
        return tfidf_topk(queries, pool, cfg["k"], ("addr",), max_df=cfg.get("max_df"), partition="block_state",
                          mats=mats)
    if name == "tfidf_name_addr":  # M5 state-partitioned
        w = cfg.get("w_name", 0.5)
        return tfidf_topk(queries, pool, cfg["k"], ("name", "addr"), (w, 1 - w), max_df=cfg.get("max_df"),
                          partition="block_state", k_null=cfg.get("k_null", 0), mats=mats)
    if name == "token_idf":       # M6
        return token_idf_topk(queries, pool, cfg["k"], cfg.get("df_cap", 50_000))
    raise ValueError(name)


def drop_null_hubs(cand: pl.DataFrame, n_queries: int, frac: float | None = 0.002, min_deg: int = 20):
    """Drop pairs produced ONLY by the empty-address (null-partition) part of M5 whose record is a candidate for more
    than max(min_deg, frac * n_queries) queries.  Such records have no address and a one-word generic name
    ('amicale', 'etablissements', 'comite' in test France reach ~5,000 S1 each); they are unresolvable.
    Val: frac=0.002 removes 1.5-4% of pairs, 10-22 of 114-153K true pairs and <=1 entity hit per universe."""
    if frac is None or "rk_tfidf_name_addr" not in cand.columns:
        return cand
    thr = max(min_deg, frac * n_queries)
    deg = cand.group_by("r").len("_deg")
    only_null = (pl.col("methods") == METHOD_BITS["tfidf_name_addr"]) & (pl.col("rk_tfidf_name_addr") > 10_000)
    return (cand.join(deg, on="r", how="left").filter(~(only_null & (pl.col("_deg") > thr))).drop("_deg"))


def generate_candidates(queries: pl.DataFrame, pool: pl.DataFrame, config: dict | None = None,
                        verbose: bool = False, timings: dict | None = None,
                        null_hub_frac: float | None = 0.002) -> pl.DataFrame:
    """Union of the configured methods for ONE country / universe.
    queries/pool: normalized frames with int32 `q` / `r`; run improve_name_latin() first (India), add_keys() is
    applied here if needed.  Returns one row per distinct (q, r) with `methods` (bitmask, METHOD_BITS),
    s_<method> (score; exact methods: 1/block size) and rk_<method> (rank; top-K methods) - null when the method
    did not produce the pair.  These columns are ready-made matcher features."""
    config = DEFAULT_CONFIG if config is None else config
    if "street_core" not in queries.columns:
        queries = add_keys(queries)
    if "street_core" not in pool.columns:
        pool = add_keys(pool)
    mats: dict = {}
    parts = []
    for name, cfg in config.items():
        t0 = time.perf_counter()
        c = run_method(name, cfg, queries, pool, mats)
        cols = ["q", "r", pl.col("score").alias(f"s_{name}")]
        if "rank" in c.columns:
            cols.append(pl.col("rank").alias(f"rk_{name}"))
        parts.append(c.select(*cols, methods=pl.lit(METHOD_BITS[name], pl.Int32)))
        dt = time.perf_counter() - t0
        if timings is not None:
            timings[name] = dt
        if verbose:
            print(f"  {name}: {c.height:,} pairs {dt:.1f}s", flush=True)
        del c
    del mats
    gc.collect()
    allp = pl.concat(parts, how="diagonal_relaxed")
    del parts
    feat = [x for x in allp.columns if x.startswith("s_") or x.startswith("rk_")]
    aggs = [pl.col(x).max() if x.startswith("s_") else pl.col(x).min() for x in feat]
    out = allp.group_by("q", "r").agg(pl.col("methods").sum(), *aggs)
    return drop_null_hubs(out, queries.height, null_hub_frac)


def block_entities(s1_norm: pl.DataFrame, pool_norm: pl.DataFrame, pool_raw: pl.DataFrame | None = None,
                   config: dict | None = None, verbose: bool = False, timings: dict | None = None,
                   null_hub_frac: float | None = 0.002) -> pl.DataFrame:
    """Test-time helper for ONE country (never mix countries in one call).
    s1_norm / pool_norm: rows of data_cache/norm_<split>_s1 / norm_<split>_s2 + s3 of that country;
    pool_raw: the matching raw rows (entity_id, business_name, business_address, country) - only the Indic-name
    records are used (India); None skips the translit re-normalisation.
    Returns s1_id, rec_id, methods, s_<method>, rk_<method>."""
    q = add_keys(improve_name_latin(s1_norm, None)).with_row_index("q").with_columns(pl.col("q").cast(pl.Int32))
    p = add_keys(improve_name_latin(pool_norm, pool_raw)).with_row_index("r").with_columns(pl.col("r").cast(pl.Int32))
    c = generate_candidates(q, p, config, verbose, timings, null_hub_frac)
    return (c.join(q.select("q", pl.col("entity_id").alias("s1_id")), on="q")
            .join(p.select("r", pl.col("entity_id").alias("rec_id")), on="r").drop("q", "r"))
