"""BM_A step 1: reverse NAME blocking.  For every pool record of a universe, the top-K universe S1s by char-3gram
(word-bounded) TF-IDF cosine of the P2 latin name (n_lat; S1 side = index, record side = query, query grams with
S1 document frequency > MAX_DF pruned for speed).  Identical code for val/train universes and test countries.

  python rb_block.py IN|US_A|US_B|test_US|test_India   -> rev_<u>.parquet (rec_id, s1_id, cos, rk, in_union, a_empty)
Pools: IN = all train-India records; US_A/US_B = records owned by the universe's S1s + records of S1s donated to it
(val_split donor_to) + ALL US orphan records (conservative: more distractors than the teammate's 79.3% sample);
test_<c> = all test S2/S3 records of the country.  S1 set = every S1 of the universe (all folds / roles) or of the
test country.
"""
from __future__ import annotations
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os, sys, time
os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("BLOCKING_THREADS", "24")
sys.path.insert(0, _TM_ROOT + "/ber_stage3/teammate_src")
import numpy as np
import polars as pl
from src.blocking import SparseIndex, topk

D = _TM_ROOT + "/ber_stage3/data/"
P2 = _TM_P2 + "/"
RAW = _TM_ROOT + "/ce_run/data_cache/"
OUT = _TM_ROOT + "/bmiss/BM_A/"
TOPK = 5
MAX_DF = int(os.environ.get("RB_MAX_DF", "10000"))


def sets(u: str):
    """-> s1 frame (entity_id, n_lat), record frame (entity_id, n_lat, a_empty), union (s1_id, rec_id)"""
    cols = ["entity_id", "n_lat", "a_empty"]
    if u.startswith("test_"):
        c = u[5:]
        s1 = pl.read_parquet(P2 + "norm_test_s1.parquet", columns=cols + ["country"]).filter(pl.col("country") == c)
        rc = pl.concat([pl.read_parquet(P2 + f"norm_test_s{k}.parquet", columns=cols + ["country"]) for k in (2, 3)]) \
            .filter(pl.col("country") == c)
        un = pl.read_parquet(D + f"prepruner/pre_pruner_test/cand_test_{c}.parquet", columns=["s1_id", "rec_id"])
        return s1.drop("country"), rc.drop("country"), un
    spl = pl.read_parquet(D + "val_split_s1_ids.parquet", columns=["s1_id", "universe", "donor_to"])
    us1 = spl.filter(pl.col("universe") == u)
    s1 = pl.read_parquet(P2 + "norm_train_s1.parquet", columns=cols).join(
        us1.select(pl.col("s1_id").alias("entity_id")), on="entity_id", how="semi")
    rc = pl.concat([pl.read_parquet(P2 + f"norm_train_s{k}.parquet", columns=cols + ["country"]) for k in (2, 3)])
    ctry = "India" if u == "IN" else "US"
    rc = rc.filter(pl.col("country") == ctry).drop("country")
    if u != "IN":
        gt = pl.read_parquet(D + "train_gt_pairs.parquet", columns=["s1_id", "rec_id"])
        own = gt.join(spl, on="s1_id", how="left")
        keep_owned = own.filter((pl.col("universe") == u) | (pl.col("donor_to") == u)).select("rec_id").unique()
        orphans = rc.select("entity_id").join(gt.select(pl.col("rec_id").alias("entity_id")), on="entity_id", how="anti")
        ids = pl.concat([keep_owned.rename({"rec_id": "entity_id"}), orphans]).unique()
        rc = rc.join(ids, on="entity_id", how="semi")
    un = pl.read_parquet(D + f"prepruner/pre_pruner_val_train/pp_{u}.parquet", columns=["s1_id", "rec_id"])
    return s1, rc, un


def main(u: str):
    t0 = time.time()
    s1, rc, un = sets(u)
    print(f"{u}: S1 {s1.height:,} records {rc.height:,} union {un.height:,}  ({time.time()-t0:.0f}s)", flush=True)
    s1 = s1.with_columns(pl.col("n_lat").fill_null(""))
    rc = rc.with_columns(pl.col("n_lat").fill_null(""))
    idx = SparseIndex(analyzer="char_wb", n=3, sublinear=True, weighting="tfidf", max_df=MAX_DF).fit(s1["n_lat"])
    Q = idx.transform(rc["n_lat"])
    print(f"index {idx.P.shape} nnz {idx.P.nnz:,}; Q nnz {Q.nnz:,}  ({time.time()-t0:.0f}s)", flush=True)
    PT = idx.P.T.tocsr()
    parts = []
    CH = 200_000
    for s in range(0, Q.shape[0], CH):
        parts.append(topk(Q[s:s + CH], idx.P, TOPK, PT=PT, q_ids=np.arange(s, min(s + CH, Q.shape[0])), qchunk=CH))
        print(f"  {min(s + CH, Q.shape[0]):,}/{Q.shape[0]:,}  ({time.time()-t0:.0f}s)", flush=True)
    r = pl.concat(parts)
    s1ids = s1["entity_id"].to_numpy()
    rids = rc["entity_id"].to_numpy()
    out = pl.DataFrame({"rec_id": rids[r["q"].to_numpy()], "s1_id": s1ids[r["r"].to_numpy()],
                        "cos": r["score"].to_numpy(), "rk": r["rank"].to_numpy()})
    out = out.join(un.with_columns(in_union=pl.lit(True)), on=["s1_id", "rec_id"], how="left") \
        .with_columns(pl.col("in_union").fill_null(False)) \
        .join(rc.select(pl.col("entity_id").alias("rec_id"), pl.col("a_empty").fill_null(False)), on="rec_id", how="left")
    out.write_parquet(OUT + f"rev_{u}.parquet")
    print(f"{u}: {out.height:,} rows, top-1 not in union {out.filter((pl.col('rk') == 1) & ~pl.col('in_union')).height:,} "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
