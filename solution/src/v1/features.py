"""v1 phase A2: new pair features for the matcher (report eda_outputs/04b_features.md, log 04b_features.log).

All features are vectorised (polars + rapidfuzz cpdist); Python only runs over UNIQUE tokens / addresses / Indic names.
Nothing here is fitted on labels. The only learned resource used is src/translit.py's Indic dictionary (fit on
train-role pairs only), and it is always shipped with its out-of-vocabulary guard (group b, protocol rule 5).

Public API
----------
extra_pair_features(pairs, s1, pool, chunk=2_000_000, n_threads=None) -> pl.DataFrame
    pairs : (s1_id, rec_id) candidate pairs (other columns are ignored). Every s1_id must be in `s1`, every rec_id
            in `pool`.
    s1    : ALL S1 entities of the universe (val: train universe US_A / US_B / IN, all roles) or of the test country.
            Needs the normalizer columns entity_id, country, name_latin, name_script, name_alt, addr_clean,
            house_number, state_code (data_cache/norm_*_s1.parquet) PLUS the raw columns business_name and
            business_address (data_cache/*_s1.parquet) of the same rows.
    pool  : ALL S2+S3 records of the same universe / test country, same columns.
            (`s1` / `pool` may instead be the outputs of prepare(); then they are used as they are.)
    Returns one row per input pair, in input order: s1_id, rec_id and XFEATURES.
    The frequency features (group h) are counted over the `s1` / `pool` frames, so pass the WHOLE universe / country,
    never only the queries being scored (label-free, same definition on val and test).

prepare(s1, pool) -> (s1p, poolp)     per-entity derived columns + frequencies (call once, reuse for many pair sets)
XGROUPS : dict group letter -> new feature names;  XFEATURES : all of them
V0_NAME_TWINS : v0 feature -> group-a twin (same metric on the improved name_latin)

Groups
------
 a  name similarity on the IMPROVED name_latin (src/blocking.improve_name_latin: Indic records re-transliterated with
    src/translit.py's dictionary, India tokens canonicalised on both sides): ratio, partial_ratio, token_set,
    token_sort, Jaro-Winkler, name-key equality, token Jaccard of the name key
 b  Indic out-of-vocabulary guard: translit.indic_oov_count(raw record name) and a >=1 flag
 c  signed house-number offset d = hn(record) - hn(S1) (null if either is missing) + flags d in PLUS_K (+K decoys),
    d in {-1,-2} (noise on true pairs), |d| >= 100 (digit edit); street-core agreement (0 missing / 1 equal /
    2 conflict, src/blocking.street_core_expr) so that the offset can be read "on the same street"
 d  acronym: raw record name is 2-5 capital letters; equals / is a prefix of the initials of the S1 name
    (03e definition: first letters of the non-legal, non-filler, non-country-tag tokens, in order)
 e  consonant-skeleton similarity (translit.skeleton per token of the improved name): token_set_ratio, token Jaccard
 f  best of main-name / name_alt (a/k/a side) similarity to the S1 name: token_set and Jaro-Winkler, alt-better flag
 g  French address key (translit.fr_address_key on the RAW address, both sides, every country): token Jaccard, equality
 h  co-location / genericity counts over the universe (country on test): S1 sharing the S1's (house number, street
    core, state) key, S1 sharing the record's key, pool records sharing the S1's key, S1 / pool counts of the
    improved name key (both sides), S1 sharing (name key, address key)
"""
from __future__ import annotations

import gc
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import translit as T  # noqa: E402
from src.blocking import STATE_MERGE, improve_name_latin, street_core_expr  # noqa: E402
from src.keys import LEGAL  # noqa: E402

N_THREADS = int(os.environ.get("V1_THREADS", os.environ.get("BV0_THREADS", "8")))

PLUS_K = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]   # 03e §3.4: +K offsets of the injected same-name same-street decoys
NEG_NOISE = [-1, -2]                         # 03e §3.4: 97-99 % true (noise on true pairs)
ACR_RE = r"^\s*[A-Z]{2,5}\s*$"               # 03e §2
INITIAL_DROP = list(dict.fromkeys(LEGAL + ["france", "india"]))  # 03e_2_acronyms.initials(): legal/filler + tags

XGROUPS = {
    "a": ["x_name_ratio", "x_name_pratio", "x_name_tset", "x_name_tsort", "x_name_jw", "x_nkey_eq",
          "x_name_tok_jacc"],
    "b": ["r_oov", "r_oov_flag"],
    "c": ["hn_d", "hn_dK", "hn_dneg", "hn_dbig", "street_eq"],
    "d": ["r_is_acr", "acr_match", "acr_prefix"],
    "e": ["skel_tset", "skel_jacc"],
    "f": ["name_best_tset", "name_best_jw", "alt_better"],
    "g": ["fr_jacc", "fr_eq"],
    "h": ["q_addr_s1freq", "r_addr_s1freq", "q_addr_poolfreq", "q_nk2_s1freq", "r_nk2_s1freq", "q_nk2_poolfreq",
          "r_nk2_poolfreq", "q_nkaddr_s1freq"],
}
XFEATURES = [f for g in XGROUPS.values() for f in g]
GROUP_NAMES = {"a": "improved-name similarity", "b": "Indic OOV guard", "c": "signed house-number offset",
               "d": "acronym = initials", "e": "consonant-skeleton similarity", "f": "best of name / name_alt",
               "g": "French address key", "h": "co-location / name-key frequency"}
# v0 feature -> group-a twin (group a "replace" = drop the v0 column, use the twin)
V0_NAME_TWINS = {"name_ratio": "x_name_ratio", "name_pratio": "x_name_pratio", "name_tset": "x_name_tset",
                 "name_tsort": "x_name_tsort", "name_jw": "x_name_jw", "nkey_eq": "x_nkey_eq",
                 "name_tok_jacc": "x_name_tok_jacc"}
# A2 decision (eda_outputs/04b_features.md): keep groups a, b, c, d, e, h (27 columns); drop f and g.
# v1 feature list = [V0_NAME_TWINS.get(f, f) for f in v0 FEATURES if f != "ctry_code"] + the non-a columns below.
KEEP_GROUPS = ["a", "b", "c", "d", "e", "h"]
KEEP_V1 = [f for g in KEEP_GROUPS for f in XGROUPS[g]]
DROP_V0 = list(V0_NAME_TWINS)  # v0 name-similarity columns replaced by their group-a twins

NORM_NEED = ["entity_id", "country", "name_latin", "name_script", "name_alt", "addr_clean", "house_number",
             "state_code"]
RAW_NEED = ["business_name", "business_address"]
_ENT_COLS = ["nm", "nk", "sk", "alt", "hn", "sc", "fr"]


# ----------------------------------------------------------------------------------------------------------------------
# per-entity preparation
# ----------------------------------------------------------------------------------------------------------------------
def _map_unique(s: pl.Series, fn, dtype=pl.String) -> pl.Series:
    """Apply a Python function once per unique value of s (nulls -> fn('')), return a row-aligned Series."""
    u = s.fill_null("").unique()
    m = pl.DataFrame({"_k": u, "_v": pl.Series([fn(x) for x in u.to_list()], dtype=dtype)})
    return s.fill_null("").to_frame("_k").join(m, on="_k", how="left", maintain_order="left")["_v"]


def _fr_key(addr: str) -> str:
    return " ".join(sorted(set(T.fr_address_key(addr))))


def _skeleton_col(nm: pl.Series) -> pl.Series:
    """Skeleton string of every token of nm (translit.skeleton, order kept, empty skeletons dropped)."""
    df = nm.fill_null("").to_frame("nm").with_row_index("_i")
    ex = df.with_columns(tok=pl.col("nm").str.split(" ")).explode("tok").filter(pl.col("tok") != "")
    u = ex["tok"].unique()
    m = pl.DataFrame({"tok": u, "_s": pl.Series([T.skeleton(t) for t in u.to_list()], dtype=pl.String)})
    ex = ex.join(m, on="tok", how="left", maintain_order="left").filter(pl.col("_s") != "")
    g = ex.group_by("_i").agg(pl.col("_s").str.join(" "))
    return df.join(g, on="_i", how="left", maintain_order="left")["_s"].fill_null("")


def _initials(col: str = "business_name") -> pl.Expr:
    s = pl.col(col).fill_null("").str.replace_all("[‘’ʼ]", "'").str.normalize("NFKD").str.replace_all(r"\p{M}", "")
    s = s.str.to_lowercase().str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars()
    toks = s.str.split(" ").list.eval(pl.element().filter((pl.element() != "") & ~pl.element().is_in(INITIAL_DROP)))
    return toks.list.eval(pl.element().str.slice(0, 1)).list.join("")


def prepare_entities(df: pl.DataFrame, side: str) -> pl.DataFrame:
    """df: normalizer columns (NORM_NEED) + raw business_name/business_address of the same rows.
    side: 's1' or 'pool'.  Returns entity_id + derived columns (see module docstring)."""
    miss = [c for c in NORM_NEED + RAW_NEED if c not in df.columns]
    if miss:
        raise ValueError(f"prepare_entities({side}): missing columns {miss}")
    raw = df.select("entity_id", "business_name", "business_address", "country")
    # improved name_latin (Indic rows re-transliterated with the translit dictionary; India tokens canonicalised)
    imp = improve_name_latin(df.select("entity_id", "country", "name_latin", "name_script"), raw)
    imp = imp.select("entity_id", nm=pl.col("name_latin").fill_null(""), nk=pl.col("name_key").fill_null(""))
    out = df.select("entity_id", "country", "name_script", "name_alt", "addr_clean", "house_number", "state_code",
                    "business_name", "business_address").join(imp, on="entity_id", how="left",
                                                                maintain_order="left")
    if out.height != df.height:
        raise ValueError("prepare_entities: entity_id must be unique")
    del imp
    out = out.with_columns(
        street_core_expr(),
        alt=pl.col("name_alt").fill_null(""),
        hn=pl.col("house_number").str.slice(0, 12).cast(pl.Int64, strict=False),
        bst=pl.col("state_code").replace(STATE_MERGE),
    ).rename({"street_core": "sc"})
    out = out.with_columns(sk=_skeleton_col(out["nm"]), fr=_map_unique(out["business_address"], _fr_key))
    if side == "s1":
        out = out.with_columns(ini=_initials())
    else:
        is_acr = pl.col("business_name").fill_null("").str.contains(ACR_RE)
        nonlat = out["name_script"] != "latin"
        oov = np.zeros(out.height, np.int16)
        idx = np.flatnonzero(nonlat.to_numpy())
        if len(idx):
            oov[idx] = _map_unique(out["business_name"].gather(idx), T.indic_oov_count, pl.Int16).to_numpy()
        out = out.with_columns(
            acr=pl.when(is_acr).then(pl.col("business_name").str.strip_chars().str.to_lowercase()),
            oov=pl.Series(oov),
        )
    out = out.with_columns(
        akey=pl.when(pl.col("hn").is_not_null() & pl.col("sc").is_not_null())
        .then(pl.col("hn").cast(pl.String) + "|" + pl.col("sc") + "|" + pl.col("bst").fill_null("")))
    keep = ["entity_id", *_ENT_COLS, "akey"] + (["ini"] if side == "s1" else ["acr", "oov"])
    return out.select(keep)


def entity_context(s1p: pl.DataFrame, poolp: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Label-free frequencies over ALL S1 / pool rows given (universe on val, country on test)."""
    a_s1 = s1p.filter(pl.col("akey").is_not_null()).group_by("akey").len("_a_s1")
    a_pool = poolp.filter(pl.col("akey").is_not_null()).group_by("akey").len("_a_pool")
    n_s1 = s1p.filter(pl.col("nk") != "").group_by("nk").len("_n_s1")
    n_pool = poolp.filter(pl.col("nk") != "").group_by("nk").len("_n_pool")
    na_s1 = s1p.filter(pl.col("akey").is_not_null() & (pl.col("nk") != "")).group_by("nk", "akey").len("_na_s1")
    i32 = pl.Int32
    s1c = (s1p.join(a_s1, on="akey", how="left", maintain_order="left")
           .join(a_pool, on="akey", how="left", maintain_order="left")
           .join(n_s1, on="nk", how="left", maintain_order="left")
           .join(n_pool, on="nk", how="left", maintain_order="left")
           .join(na_s1, on=["nk", "akey"], how="left", maintain_order="left")
           .with_columns(q_addr_s1freq=pl.col("_a_s1").fill_null(0).cast(i32),
                         q_addr_poolfreq=pl.col("_a_pool").fill_null(0).cast(i32),
                         q_nk2_s1freq=pl.col("_n_s1").fill_null(0).cast(i32),
                         q_nk2_poolfreq=pl.col("_n_pool").fill_null(0).cast(i32),
                         q_nkaddr_s1freq=pl.col("_na_s1").fill_null(0).cast(i32))
           .drop("_a_s1", "_a_pool", "_n_s1", "_n_pool", "_na_s1"))
    pc = (poolp.join(a_s1, on="akey", how="left", maintain_order="left")
          .join(n_s1, on="nk", how="left", maintain_order="left")
          .join(n_pool, on="nk", how="left", maintain_order="left")
          .with_columns(r_addr_s1freq=pl.col("_a_s1").fill_null(0).cast(i32),
                        r_nk2_s1freq=pl.col("_n_s1").fill_null(0).cast(i32),
                        r_nk2_poolfreq=pl.col("_n_pool").fill_null(0).cast(i32))
          .drop("_a_s1", "_n_s1", "_n_pool"))
    return s1c, pc


def prepare(s1: pl.DataFrame, pool: pl.DataFrame, verbose: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    t0 = time.time()
    s1p = prepare_entities(s1, "s1")
    t1 = time.time()
    poolp = prepare_entities(pool, "pool")
    t2 = time.time()
    s1p, poolp = entity_context(s1p, poolp)
    if verbose:
        print(f"  prepare: s1 {s1.height:,} rows {t1 - t0:.0f}s, pool {pool.height:,} rows {t2 - t1:.0f}s, "
              f"context {time.time() - t2:.0f}s", flush=True)
    return s1p, poolp


def _is_prepared(df: pl.DataFrame) -> bool:
    return all(c in df.columns for c in _ENT_COLS)


# ----------------------------------------------------------------------------------------------------------------------
# pair features
# ----------------------------------------------------------------------------------------------------------------------
def _tokjacc(a: str, b: str) -> pl.Expr:
    la = pl.col(a).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    lb = pl.col(b).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    inter = la.list.set_intersection(lb).list.len()
    uni = la.list.set_union(lb).list.len()
    return (inter / pl.max_horizontal(uni, 1)).cast(pl.Float32)


def _cd(scorer, a, b, nt):
    return process.cpdist(a, b, scorer=scorer, workers=nt, dtype=np.float32)


def _pair_chunk(A: pl.DataFrame, B: pl.DataFrame, nt: int) -> pl.DataFrame:
    na, nb = A["nm"].to_list(), B["nm"].to_list()
    f = {
        "x_name_ratio": _cd(fuzz.ratio, na, nb, nt),
        "x_name_pratio": _cd(fuzz.partial_ratio, na, nb, nt),
        "x_name_tset": _cd(fuzz.token_set_ratio, na, nb, nt),
        "x_name_tsort": _cd(fuzz.token_sort_ratio, na, nb, nt),
        "x_name_jw": _cd(JaroWinkler.normalized_similarity, na, nb, nt),
    }
    # group f: alt sides (only rows where an alt exists; others keep the main-name score)
    alt_a, alt_b = A["alt"].to_numpy(), B["alt"].to_numpy()
    best_t = f["x_name_tset"].copy()
    best_j = f["x_name_jw"].copy()
    for alt, other, alt_is_a in ((alt_b, na, False), (alt_a, nb, True)):
        idx = np.flatnonzero(alt != "")
        if len(idx):
            s_alt = [alt[i] for i in idx]
            s_oth = [other[i] for i in idx]
            x, y = (s_alt, s_oth) if alt_is_a else (s_oth, s_alt)
            best_t[idx] = np.maximum(best_t[idx], _cd(fuzz.token_set_ratio, x, y, nt))
            best_j[idx] = np.maximum(best_j[idx], _cd(JaroWinkler.normalized_similarity, x, y, nt))
    f["name_best_tset"] = best_t
    f["name_best_jw"] = best_j
    f["alt_better"] = ((best_t > f["x_name_tset"]) | (best_j > f["x_name_jw"])).astype(np.int8)
    del na, nb
    f["skel_tset"] = _cd(fuzz.token_set_ratio, A["sk"].to_list(), B["sk"].to_list(), nt)
    x = pl.concat([A.rename({c: f"a_{c}" for c in A.columns}), B.rename({c: f"b_{c}" for c in B.columns})],
                  how="horizontal")
    d = pl.col("b_hn") - pl.col("a_hn")
    out = x.select(
        x_nkey_eq=((pl.col("a_nk") == pl.col("b_nk")) & (pl.col("a_nk") != "")).cast(pl.Int8),
        x_name_tok_jacc=_tokjacc("a_nk", "b_nk"),
        r_oov=pl.col("b_oov").cast(pl.Int16),
        r_oov_flag=(pl.col("b_oov") > 0).cast(pl.Int8),
        hn_d=d.clip(-1_000_000, 1_000_000).cast(pl.Float32),
        hn_dK=d.is_in(PLUS_K).fill_null(False).cast(pl.Int8),
        hn_dneg=d.is_in(NEG_NOISE).fill_null(False).cast(pl.Int8),
        hn_dbig=(d.abs() >= 100).fill_null(False).cast(pl.Int8),
        street_eq=pl.when(pl.col("a_sc").is_null() | pl.col("b_sc").is_null()).then(0)
        .when(pl.col("a_sc") == pl.col("b_sc")).then(1).otherwise(2).cast(pl.Int8),
        r_is_acr=pl.col("b_acr").is_not_null().cast(pl.Int8),
        acr_match=((pl.col("b_acr") == pl.col("a_ini")) & (pl.col("a_ini") != "")).fill_null(False).cast(pl.Int8),
        acr_prefix=(pl.col("a_ini").str.starts_with(pl.col("b_acr")) & (pl.col("a_ini") != ""))
        .fill_null(False).cast(pl.Int8),
        skel_jacc=_tokjacc("a_sk", "b_sk"),
        fr_jacc=_tokjacc("a_fr", "b_fr"),
        fr_eq=((pl.col("a_fr") == pl.col("b_fr")) & (pl.col("a_fr") != "")).cast(pl.Int8),
        q_addr_s1freq="a_q_addr_s1freq", r_addr_s1freq="b_r_addr_s1freq", q_addr_poolfreq="a_q_addr_poolfreq",
        q_nk2_s1freq="a_q_nk2_s1freq", r_nk2_s1freq="b_r_nk2_s1freq", q_nk2_poolfreq="a_q_nk2_poolfreq",
        r_nk2_poolfreq="b_r_nk2_poolfreq", q_nkaddr_s1freq="a_q_nkaddr_s1freq",
    )
    out = out.with_columns(**{k: pl.Series(v) for k, v in f.items()})
    return out.select(XFEATURES)


_S1_PAIR_COLS = ["nm", "nk", "sk", "alt", "hn", "sc", "fr", "ini", "q_addr_s1freq", "q_addr_poolfreq",
                 "q_nk2_s1freq", "q_nk2_poolfreq", "q_nkaddr_s1freq"]
_POOL_PAIR_COLS = ["nm", "nk", "sk", "alt", "hn", "sc", "fr", "acr", "oov", "r_addr_s1freq", "r_nk2_s1freq",
                   "r_nk2_poolfreq"]


def extra_pair_features(pairs: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame, chunk: int = 2_000_000,
                        n_threads: int | None = None, verbose: bool = False) -> pl.DataFrame:
    """See module docstring. Returns s1_id, rec_id + XFEATURES, row-aligned with `pairs`."""
    nt = n_threads or N_THREADS
    if not (_is_prepared(s1) and _is_prepared(pool)):
        s1, pool = prepare(s1, pool, verbose=verbose)
    s1i = s1.select("entity_id").with_row_index("_q")
    pi = pool.select("entity_id").with_row_index("_r")
    idx = (pairs.select("s1_id", "rec_id")
           .join(s1i, left_on="s1_id", right_on="entity_id", how="left", maintain_order="left")
           .join(pi, left_on="rec_id", right_on="entity_id", how="left", maintain_order="left"))
    nq, nr = idx["_q"].null_count(), idx["_r"].null_count()
    if nq or nr:
        raise ValueError(f"extra_pair_features: {nq} pairs with unknown s1_id, {nr} with unknown rec_id")
    qa_all, rb_all = idx["_q"].to_numpy().astype(np.int64), idx["_r"].to_numpy().astype(np.int64)
    S = s1.select(_S1_PAIR_COLS)
    P = pool.select(_POOL_PAIR_COLS)
    outs = []
    for c0 in range(0, idx.height, chunk):
        t0 = time.time()
        A = S[qa_all[c0:c0 + chunk]]
        B = P[rb_all[c0:c0 + chunk]]
        outs.append(_pair_chunk(A, B, nt))
        del A, B
        gc.collect()
        if verbose:
            print(f"  pairs {c0 + min(chunk, idx.height - c0):,}/{idx.height:,} ({time.time() - t0:.1f}s)", flush=True)
    out = pl.concat(outs) if outs else pl.DataFrame(schema={f: pl.Float32 for f in XFEATURES})
    return pl.concat([idx.select("s1_id", "rec_id"), out], how="horizontal")


# ----------------------------------------------------------------------------------------------------------------------
# loaders for the train universes / test countries (norm + raw columns in one frame)
# ----------------------------------------------------------------------------------------------------------------------
CACHE = ROOT / "data_cache"


def load_universe_frames(universe: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(s1, pool) for a train universe (US_A / US_B / IN): ALL S1 of the universe (all roles) and all records with
    in_<U>, each with NORM_NEED + RAW_NEED columns."""
    from src.split import load_split, record_universe
    ids = load_split().filter(pl.col("universe") == universe).select(pl.col("s1_id").alias("entity_id"))
    s1 = (pl.read_parquet(CACHE / "norm_train_s1.parquet", columns=NORM_NEED).join(ids, on="entity_id", how="semi")
          .join(pl.read_parquet(CACHE / "train_s1.parquet", columns=["entity_id"] + RAW_NEED), on="entity_id",
                how="left"))
    rids = record_universe().filter(pl.col(f"in_{universe}")).select(pl.col("rec_id").alias("entity_id"))
    pool = pl.concat([
        pl.read_parquet(CACHE / f"norm_train_{s}.parquet", columns=NORM_NEED).join(rids, on="entity_id", how="semi")
        .join(pl.read_parquet(CACHE / f"train_{s}.parquet", columns=["entity_id"] + RAW_NEED), on="entity_id",
              how="left") for s in ("s2", "s3")])
    return s1, pool


def load_test_frames(country: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(s1, pool) for one test country, NORM_NEED + RAW_NEED columns."""
    def _one(s):
        n = pl.read_parquet(CACHE / f"norm_test_{s}.parquet", columns=NORM_NEED).filter(pl.col("country") == country)
        r = pl.read_parquet(CACHE / f"test_{s}.parquet", columns=["entity_id"] + RAW_NEED)
        return n.join(r, on="entity_id", how="left")
    return _one("s1"), pl.concat([_one("s2"), _one("s3")])
