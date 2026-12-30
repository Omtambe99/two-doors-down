"""Reverse competition: for every pool record, retrieve its top-K S1 entities in the world.

Why: ~96% of empty-address records are owned by SOME S1 (orphans rarely have empty addresses), and look-alike FPs
are records whose best S1 is someone else. Knowing the record's own ranking of S1 candidates resolves both.
  records with a state (detected or inferred): combined 0.5*cos_name + 0.5*cos_addr against S1 of the same state
  records without a state (mostly empty address): name-only cosine against all S1 of the country
Output per (cand_id, query_id): rv_cos, rv_rank (1 = record's best S1).
"""
import numpy as np
import polars as pl
import scipy.sparse as sp
import sparse_dot_topn as sdt
from sklearn.feature_extraction.text import TfidfVectorizer

from p2.blocking import infer_states
from p2.common import THREADS

K_REV = 10


def _topn(A, B, k):
    if A.shape[0] == 0 or B.shape[0] == 0:
        return sp.csr_matrix((A.shape[0], B.shape[0]), dtype=np.float32)
    return sdt.sp_matmul_topn(A, B.T.tocsr(), top_n=k, threshold=0.05, sort=True, n_threads=THREADS)


def reverse_topk(s1: pl.DataFrame, pool: pl.DataFrame, k: int = K_REV, log=print) -> pl.DataFrame:
    pool = infer_states(s1, pool)
    vn = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, sublinear_tf=True, dtype=np.float32)
    va = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, sublinear_tf=True, dtype=np.float32)
    Sn = vn.fit_transform(s1["n_core"].to_list())
    Sa = va.fit_transform(s1["a_text"].to_list())
    Rn = vn.transform(pool["n_core"].to_list())
    Ra = va.transform(pool["a_text"].to_list())
    h = np.float32(np.sqrt(0.5))
    Sc = sp.hstack([Sn * h, Sa * h]).tocsr()
    Rc = sp.hstack([Rn * h, Ra * h]).tocsr()
    s_ids = s1["query_id"].to_numpy()
    r_ids = pool["cand_id"].to_numpy()
    s_part = s1["a_state"].to_numpy()
    r_part = pool["part"].to_numpy()
    r_empty = (pool["a_text"] == "").to_numpy()
    out = []

    def emit(M, ri, si):
        M = M.tocoo()
        out.append(pl.DataFrame({"cand_id": r_ids[ri][M.row], "query_id": s_ids[si][M.col], "rv_cos": M.data.astype(np.float32)}))

    for st in np.unique(r_part):
        if st == "":
            continue
        ri = np.where((r_part == st) & ~r_empty)[0]
        si = np.where(s_part == st)[0]
        if len(ri) and len(si):
            emit(_topn(Rc[ri], Sc[si], k), ri, si)
    ri = np.where((r_part == "") | r_empty)[0]
    if len(ri):
        emit(_topn(Rn[ri], Sn, k), ri, np.arange(len(s_ids)))
    rev = pl.concat(out)
    rev = rev.with_columns(pl.col("rv_cos").rank("ordinal", descending=True).over("cand_id").cast(pl.Int32).alias("rv_rank"))
    log(f"reverse top-{k}: {rev.height:,} pairs for {rev['cand_id'].n_unique():,} records")
    return rev


def rev_features(cands: pl.DataFrame, rev: pl.DataFrame) -> pl.DataFrame:
    """Join per-pair and per-record reverse-competition features onto a candidate table."""
    rec = rev.group_by("cand_id").agg(
        pl.col("rv_cos").max().alias("rv_best"),
        pl.col("rv_cos").sort(descending=True).slice(1, 1).first().alias("rv_second"),
        pl.len().alias("rv_n"),
    )
    rec = rec.join(rev.select("cand_id", "rv_cos"), on="cand_id").group_by("cand_id").agg(
        pl.col("rv_best").first(), pl.col("rv_second").first(), pl.col("rv_n").first(),
        (pl.col("rv_cos") >= pl.col("rv_best") - 0.02).sum().alias("rv_n_close"))
    out = (cands.join(rev.select("cand_id", "query_id", "rv_cos", "rv_rank"), on=["query_id", "cand_id"], how="left")
                .join(rec, on="cand_id", how="left"))
    return out.with_columns(
        pl.col("rv_rank").fill_null(99).alias("rv_rank"),
        (pl.col("rv_best") - pl.col("rv_cos")).alias("rv_gap"),
        (pl.col("rv_best") - pl.col("rv_second").fill_null(0)).alias("rv_top_margin"),
        (pl.col("rv_rank") == 1).fill_null(False).cast(pl.Float32).alias("rv_is_top1"),
    )
