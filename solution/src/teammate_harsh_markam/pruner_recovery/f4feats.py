"""fix4: label-free pair-text + query-side features for the look-alike FP bucket (stage-3 stacker add-on).

build(pairs, split) -> pairs(s1_id, rec_id) + F4 feature columns.  split = 'train' (validation, fold 0) or 'test'.
Only pair text (P2-normalised name / house number of the S1 and of the record) and the S1's own candidate list are
used -> identical definition on validation and test.  Nothing is fitted.

Features
  f4_na, f4_nb   #core tokens only in the S1 name / only in the record name
  f4_la, f4_lb   length of the best-aligned differing token pair (S1 token, record token), min Levenshtein after an
                 OCR digit->letter map; null unless 1<=na<=4 and 1<=nb<=4
  f4_lev         that Levenshtein distance
  f4_short1      la<=3 and lev==1  (one-character edit of a short / acronym token: generator decoy, not typo noise)
  f4_first       the S1 token of that pair is the first core token of the S1 name
  f4_num         numeral tokens (digits, roman ii..xii) in the full latin names: 0 none, 1 equal, 2 S1 only,
                 3 record only, 4 both present and different
  f4_hrel        house-number relation code (see HREL)
  f4_qtb         other candidates of the same S1 whose core tokens contain the record's swapped-in token tb
  f4_qta         other candidates of the same S1 whose core tokens contain the S1's swapped-out token ta
"""
from __future__ import annotations

import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import polars as pl
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

P2 = _TM_P2 + "/"
OCR = str.maketrans({"5": "s", "1": "l", "0": "o", "6": "g", "8": "b", "3": "e", "4": "a", "7": "t"})
ROMAN = r"^(?:ii|iii|iv|vi|vii|viii|ix|xi|xii)$"
HREL = ["both_empty", "rec_empty", "s1_empty", "eq", "eq_int", "trunc1", "trunc2", "ext1", "ext2", "rec_suffix",
        "s1_suffix", "plusK", "minusK", "samelen_diff", "other"]
FEATS = ["f4_na", "f4_nb", "f4_la", "f4_lb", "f4_lev", "f4_short1", "f4_first", "f4_num", "f4_hrel", "f4_qtb", "f4_qta"]


def _norm(split: str, ids: pl.DataFrame, srcs, suffix: str) -> pl.DataFrame:
    d = pl.concat([pl.read_parquet(P2 + f"norm_{split}_{s}.parquet", columns=["entity_id", "n_lat", "n_core", "a_house"])
                   for s in srcs]).join(ids, on="entity_id", how="semi")
    return d.rename({c: c + suffix for c in ("n_lat", "n_core", "a_house")})


def build(pairs: pl.DataFrame, split: str, workers: int = 6) -> pl.DataFrame:
    K = ["s1_id", "rec_id"]
    x = pairs.select(K).unique().with_row_index("pid")
    s1 = _norm(split, x.select(pl.col("s1_id").alias("entity_id")).unique(), ["s1"], "_1").rename({"entity_id": "s1_id"})
    rc = _norm(split, x.select(pl.col("rec_id").alias("entity_id")).unique(), ["s2", "s3"], "_2").rename({"entity_id": "rec_id"})
    x = x.join(s1, on="s1_id", how="left").join(rc, on="rec_id", how="left")
    tok = lambda c: pl.col(c).fill_null("").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    x = x.with_columns(a=tok("n_core_1"), b=tok("n_core_2"), la_all=tok("n_lat_1"), lb_all=tok("n_lat_2"))
    x = x.with_columns(oa=pl.col("a").list.set_difference("b"), ob=pl.col("b").list.set_difference("a"),
                       first_a=pl.col("a").list.first())
    x = x.with_columns(f4_na=pl.col("oa").list.len().cast(pl.Int32), f4_nb=pl.col("ob").list.len().cast(pl.Int32))

    # ---- best-aligned differing token pair
    sub = x.filter(pl.col("f4_na").is_between(1, 4) & pl.col("f4_nb").is_between(1, 4)).select("pid", "oa", "ob", "first_a")
    e = sub.explode("oa").explode("ob")
    ta = [s.translate(OCR) for s in e["oa"].to_list()]
    tb = [s.translate(OCR) for s in e["ob"].to_list()]
    e = e.with_columns(lev=pl.Series(process.cpdist(ta, tb, scorer=Levenshtein.distance, workers=workers)).cast(pl.Int32),
                       la=pl.col("oa").str.len_chars().cast(pl.Int32), lb=pl.col("ob").str.len_chars().cast(pl.Int32))
    del ta, tb
    best = (e.sort(["pid", "lev", "oa", "ob"]).group_by("pid", maintain_order=True).first()
            .select("pid", pl.col("oa").alias("ta"), pl.col("ob").alias("tb"), pl.col("la").alias("f4_la"),
                    pl.col("lb").alias("f4_lb"), pl.col("lev").alias("f4_lev"),
                    (pl.col("oa") == pl.col("first_a")).cast(pl.Int8).alias("f4_first")))
    x = x.join(best, on="pid", how="left")
    x = x.with_columns(f4_short1=((pl.col("f4_la") <= 3) & (pl.col("f4_lev") == 1)).cast(pl.Int8))

    # ---- numeral tokens in the full latin names
    isnum = pl.element().str.contains(r"^\d+$") | pl.element().str.contains(ROMAN)
    x = x.with_columns(n1=pl.col("la_all").list.eval(pl.element().filter(isnum)).list.unique().list.sort(),
                       n2=pl.col("lb_all").list.eval(pl.element().filter(isnum)).list.unique().list.sort())
    h1n, h2n = pl.col("n1").list.len() > 0, pl.col("n2").list.len() > 0
    x = x.with_columns(f4_num=pl.when(~h1n & ~h2n).then(0).when(h1n & h2n & (pl.col("n1") == pl.col("n2"))).then(1)
                       .when(h1n & ~h2n).then(2).when(~h1n & h2n).then(3).otherwise(4).cast(pl.Int8))

    # ---- house-number relation
    h1 = pl.col("a_house_1").fill_null(""); h2 = pl.col("a_house_2").fill_null("")
    i1 = h1.cast(pl.Int64, strict=False); i2 = h2.cast(pl.Int64, strict=False)
    l1, l2 = h1.str.len_chars(), h2.str.len_chars()
    rel = (pl.when((h1 == "") & (h2 == "")).then(pl.lit("both_empty")).when(h2 == "").then(pl.lit("rec_empty"))
           .when(h1 == "").then(pl.lit("s1_empty")).when(h1 == h2).then(pl.lit("eq"))
           .when(i1.is_not_null() & (i1 == i2)).then(pl.lit("eq_int"))
           .when(h1.str.starts_with(h2) & (l1 - l2 == 1)).then(pl.lit("trunc1"))
           .when(h1.str.starts_with(h2)).then(pl.lit("trunc2"))
           .when(h2.str.starts_with(h1) & (l2 - l1 == 1)).then(pl.lit("ext1"))
           .when(h2.str.starts_with(h1)).then(pl.lit("ext2"))
           .when(h1.str.ends_with(h2)).then(pl.lit("rec_suffix")).when(h2.str.ends_with(h1)).then(pl.lit("s1_suffix"))
           .when((i2 - i1 > 0) & (i2 - i1 <= 20)).then(pl.lit("plusK"))
           .when((i1 - i2 > 0) & (i1 - i2 <= 20)).then(pl.lit("minusK"))
           .when(l1 == l2).then(pl.lit("samelen_diff")).otherwise(pl.lit("other")))
    x = x.with_columns(f4_hrel=rel.replace_strict({k: i for i, k in enumerate(HREL)}, return_dtype=pl.Int8))

    # ---- query-side: how many OTHER candidates of this S1 carry tb / ta among their core tokens
    tk = (x.select("s1_id", "rec_id", pl.col("b").alias("tok")).explode("tok").filter(pl.col("tok").is_not_null())
          .unique().group_by("s1_id", "tok").len("cnt"))
    x = (x.join(tk.rename({"tok": "tb", "cnt": "c_tb"}), on=["s1_id", "tb"], how="left")
         .join(tk.rename({"tok": "ta", "cnt": "c_ta"}), on=["s1_id", "ta"], how="left"))
    # the record itself contains tb (never ta): subtract itself for tb
    x = x.with_columns(f4_qtb=pl.when(pl.col("tb").is_not_null()).then(pl.col("c_tb").fill_null(1) - 1).cast(pl.Int32),
                       f4_qta=pl.when(pl.col("ta").is_not_null()).then(pl.col("c_ta").fill_null(0)).cast(pl.Int32))
    out = x.sort("pid").select(K + FEATS)
    return pairs.join(out, on=K, how="left")


# ---------------------------------------------------------------- optional: universe-level token document frequency
# DF of a core token over ALL S1 names of the pair's universe (validation: train universe US_A / US_B / IN, every role;
# test: every test S1 of the country).  S1 text only (no scores, no candidate sets, no labels) -> the same definition
# on validation and test, like the teammate's group-h counts.
DFFEATS = ["f4_dfa", "f4_dfb"]


def universe_df(split: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """-> (s1_id -> univ map, (univ, tok, df) table)"""
    s1 = pl.read_parquet(P2 + f"norm_{split}_s1.parquet", columns=["entity_id", "country", "n_core"])
    if split == "train":
        sp = pl.read_parquet(_TM_ROOT + "/ber_stage3/data/val_split_s1_ids.parquet",
                             columns=["s1_id", "universe"])
        s1 = s1.join(sp.rename({"s1_id": "entity_id", "universe": "univ"}), on="entity_id", how="inner")
    else:
        s1 = s1.filter(pl.col("country").is_in(["US", "India"])).with_columns(univ=pl.col("country"))
    m = s1.select(pl.col("entity_id").alias("s1_id"), "univ")
    t = (s1.select("entity_id", "univ", tok=pl.col("n_core").str.split(" ")).explode("tok")
         .filter(pl.col("tok").is_not_null() & (pl.col("tok") != "")).unique()
         .group_by("univ", "tok").len("df"))
    return m, t


def add_df(pairs_feats: pl.DataFrame, split: str) -> pl.DataFrame:
    """pairs_feats: output of build() (needs s1_id, rec_id); recomputes ta/tb and joins log10(1+DF)."""
    K = ["s1_id", "rec_id"]
    m, t = universe_df(split)
    x = pairs_feats.select(K).unique()
    s1 = _norm(split, x.select(pl.col("s1_id").alias("entity_id")).unique(), ["s1"], "_1").rename({"entity_id": "s1_id"})
    rc = _norm(split, x.select(pl.col("rec_id").alias("entity_id")).unique(), ["s2", "s3"], "_2").rename({"entity_id": "rec_id"})
    x = x.join(s1, on="s1_id", how="left").join(rc, on="rec_id", how="left").with_row_index("pid")
    tok = lambda c: pl.col(c).fill_null("").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    x = x.with_columns(a=tok("n_core_1"), b=tok("n_core_2"))
    x = x.with_columns(oa=pl.col("a").list.set_difference("b"), ob=pl.col("b").list.set_difference("a"))
    x = x.with_columns(na=pl.col("oa").list.len(), nb=pl.col("ob").list.len())
    sub = x.filter(pl.col("na").is_between(1, 4) & pl.col("nb").is_between(1, 4)).select("pid", "oa", "ob")
    e = sub.explode("oa").explode("ob")
    ta = [s.translate(OCR) for s in e["oa"].to_list()]
    tb = [s.translate(OCR) for s in e["ob"].to_list()]
    e = e.with_columns(lev=pl.Series(process.cpdist(ta, tb, scorer=Levenshtein.distance, workers=6)).cast(pl.Int32))
    best = e.sort(["pid", "lev", "oa", "ob"]).group_by("pid", maintain_order=True).first().select(
        "pid", pl.col("oa").alias("ta"), pl.col("ob").alias("tb"))
    x = x.join(best, on="pid", how="left").join(m, on="s1_id", how="left")
    x = (x.join(t.rename({"tok": "ta", "df": "dfa"}), on=["univ", "ta"], how="left")
         .join(t.rename({"tok": "tb", "df": "dfb"}), on=["univ", "tb"], how="left"))
    x = x.with_columns(f4_dfa=pl.when(pl.col("ta").is_not_null()).then((pl.col("dfa").fill_null(0) + 1).log10()),
                       f4_dfb=pl.when(pl.col("tb").is_not_null()).then((pl.col("dfb").fill_null(0) + 1).log10()))
    return pairs_feats.join(x.select(K + DFFEATS), on=K, how="left")


# ---------------------------------------------------------------- extra pair-text: legal-form relation, generic words
XFEATS = ["f4_lrel", "f4_gen"]
GENERIC = ["center", "centre", "service", "services", "partner", "partners"]   # generator's generic swap vocabulary


def add_extra(pairs: pl.DataFrame, split: str) -> pl.DataFrame:
    """f4_lrel: 0 same legal form, 1 S1 none / record adds one, 2 record drops it, 3 changed;
    f4_gen: 1 if a record-only core token is a generic word, 2 if an S1-only one is, 3 both, 0 none."""
    K = ["s1_id", "rec_id"]
    x = pairs.select(K).unique()
    rd = lambda s, sfx: (pl.concat([pl.read_parquet(P2 + f"norm_{split}_{k}.parquet", columns=["entity_id", "n_core", "n_legal"])
                                    for k in s]).rename({"n_core": "c" + sfx, "n_legal": "l" + sfx}))
    s1 = rd(["s1"], "1").join(x.select(pl.col("s1_id").alias("entity_id")).unique(), on="entity_id", how="semi").rename({"entity_id": "s1_id"})
    rc = rd(["s2", "s3"], "2").join(x.select(pl.col("rec_id").alias("entity_id")).unique(), on="entity_id", how="semi").rename({"entity_id": "rec_id"})
    x = x.join(s1, on="s1_id", how="left").join(rc, on="rec_id", how="left")
    l1, l2 = pl.col("l1").fill_null(""), pl.col("l2").fill_null("")
    tok = lambda c: pl.col(c).fill_null("").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    x = x.with_columns(a=tok("c1"), b=tok("c2"))
    x = x.with_columns(oa=pl.col("a").list.set_difference("b"), ob=pl.col("b").list.set_difference("a"))
    gb = pl.col("ob").list.eval(pl.element().is_in(GENERIC)).list.any().fill_null(False)
    ga = pl.col("oa").list.eval(pl.element().is_in(GENERIC)).list.any().fill_null(False)
    x = x.with_columns(
        f4_lrel=pl.when(l1 == l2).then(0).when(l1 == "").then(1).when(l2 == "").then(2).otherwise(3).cast(pl.Int8),
        f4_gen=(gb.cast(pl.Int8) + 2 * ga.cast(pl.Int8)).cast(pl.Int8))
    return pairs.join(x.select(K + XFEATS), on=K, how="left")


# ---------------------------------------------------------------- address-number set relation
AFEATS = ["f4_anum", "f4_hin"]


def add_anum(pairs: pl.DataFrame, split: str) -> pl.DataFrame:
    """f4_anum: relation of the address-number SETS (P2 a_nums): 0 both empty, 1 one side empty, 2 equal,
    3 record subset of S1, 4 S1 subset of record, 5 overlap, 6 disjoint;  f4_hin: record house number occurs among the
    S1's address numbers (1) / not (0) / record has none (null)."""
    K = ["s1_id", "rec_id"]
    x = pairs.select(K).unique()
    rd = lambda s: pl.concat([pl.read_parquet(P2 + f"norm_{split}_{k}.parquet", columns=["entity_id", "a_nums", "a_house"])
                              for k in s])
    s1 = rd(["s1"]).join(x.select(pl.col("s1_id").alias("entity_id")).unique(), on="entity_id", how="semi").rename(
        {"entity_id": "s1_id", "a_nums": "n1", "a_house": "h1"})
    rc = rd(["s2", "s3"]).join(x.select(pl.col("rec_id").alias("entity_id")).unique(), on="entity_id", how="semi").rename(
        {"entity_id": "rec_id", "a_nums": "n2", "a_house": "h2"})
    x = x.join(s1, on="s1_id", how="left").join(rc, on="rec_id", how="left")
    tok = lambda c: pl.col(c).fill_null("").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    x = x.with_columns(A=tok("n1"), B=tok("n2"))
    la, lb = pl.col("A").list.len(), pl.col("B").list.len()
    ni = pl.col("A").list.set_intersection("B").list.len()
    x = x.with_columns(f4_anum=pl.when((la == 0) & (lb == 0)).then(0).when((la == 0) | (lb == 0)).then(1)
                       .when((ni == la) & (ni == lb)).then(2).when(ni == lb).then(3).when(ni == la).then(4)
                       .when(ni > 0).then(5).otherwise(6).cast(pl.Int8),
                       f4_hin=pl.when(pl.col("h2").fill_null("") == "").then(None)
                       .otherwise(pl.col("A").list.contains(pl.col("h2"))).cast(pl.Int8))
    return pairs.join(x.select(K + AFEATS), on=K, how="left")
