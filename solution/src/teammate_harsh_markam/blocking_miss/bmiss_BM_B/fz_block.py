"""BM_B step 1: reverse FUZZY-NAME blocking for EMPTY-ADDRESS records (identical code for val/train universes and test).

Every empty-address pool record (P2 a_empty) is a query against all S1s of its universe:
  (1) name-only char_wb 3-gram TF-IDF (P2 n_lat, sublinear, no df cap) top-TOPK S1s (pre-block);
  (2) rapidfuzz fuzz.ratio on n_lat for those pairs; S1s ranked per record by (ratio desc, tfidf cos desc).
Keeps the fuzzy top-KEEP S1s per record with record-level context: best / 2nd / 3rd ratio, # S1s tied at the best
ratio, tfidf rank/cos.
Pools / S1 sets (same as BM_A rb_block): IN = all train-India records, all IN S1s; US_A/US_B = val_split universe S1s,
records owned by them + donated to them + ALL US orphans (conservative); test_<c> = all test S1s / S2+S3 records of c.
  python fz_block.py IN|US_A|US_B|test_US|test_India   -> fzb_<u>.parquet
"""
from __future__ import annotations
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os, sys, time
os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("BLOCKING_THREADS", "16")
sys.path.insert(0, _TM_ROOT + "/ber_stage3/teammate_src")
import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from src.blocking import SparseIndex, topk

D = _TM_ROOT + "/ber_stage3/data/"
P2 = _TM_P2 + "/"
OUT = os.environ.get("FZ_OUT", _TM_ROOT + "/bmiss/BM_B/fz/")
TOPK = int(os.environ.get("FZ_TOPK", "200"))
KEEP = int(os.environ.get("FZ_KEEP", "3"))


def sets(u: str):
    cols = ["entity_id", "n_lat", "a_empty"]
    if u.startswith("test_"):
        c = u[5:]
        s1 = pl.read_parquet(P2 + "norm_test_s1.parquet", columns=cols + ["country"]).filter(pl.col("country") == c)
        rc = pl.concat([pl.read_parquet(P2 + f"norm_test_s{k}.parquet", columns=cols + ["country"]) for k in (2, 3)]) \
            .filter(pl.col("country") == c)
        return s1.drop("country"), rc.drop("country")
    spl = pl.read_parquet(D + "val_split_s1_ids.parquet", columns=["s1_id", "universe", "donor_to"])
    us1 = spl.filter(pl.col("universe") == u)
    s1 = pl.read_parquet(P2 + "norm_train_s1.parquet", columns=cols).join(
        us1.select(pl.col("s1_id").alias("entity_id")), on="entity_id", how="semi")
    rc = pl.concat([pl.read_parquet(P2 + f"norm_train_s{k}.parquet", columns=cols + ["country"]) for k in (2, 3)])
    rc = rc.filter(pl.col("country") == ("India" if u == "IN" else "US")).drop("country")
    if u != "IN":
        gt = pl.read_parquet(D + "train_gt_pairs.parquet", columns=["s1_id", "rec_id"])
        own = gt.join(spl, on="s1_id", how="left")
        keep_owned = own.filter((pl.col("universe") == u) | (pl.col("donor_to") == u)).select("rec_id").unique()
        orphans = rc.select("entity_id").join(gt.select(pl.col("rec_id").alias("entity_id")), on="entity_id", how="anti")
        ids = pl.concat([keep_owned.rename({"rec_id": "entity_id"}), orphans]).unique()
        rc = rc.join(ids, on="entity_id", how="semi")
    return s1, rc


def main(u: str):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    s1, rc = sets(u)
    s1 = s1.with_columns(pl.col("n_lat").fill_null(""))
    rc = rc.filter(pl.col("a_empty").fill_null(False) & (pl.col("n_lat").fill_null("") != ""))
    print(f"{u}: S1 {s1.height:,}  empty-address records {rc.height:,}  ({time.time()-t0:.0f}s)", flush=True)
    idx = SparseIndex(analyzer="char_wb", n=3, sublinear=True, weighting="tfidf").fit(s1["n_lat"])
    Q = idx.transform(rc["n_lat"])
    r = topk(Q, idx.P, TOPK, qchunk=20_000)
    print(f"tfidf top-{TOPK}: {r.height:,} pairs  ({time.time()-t0:.0f}s)", flush=True)
    qa = r["q"].to_numpy()
    ra = r["r"].to_numpy()
    s1n = np.array(s1["n_lat"].to_list(), dtype=object)
    rcn = np.array(rc["n_lat"].to_list(), dtype=object)
    fr = process.cpdist(list(rcn[qa]), list(s1n[ra]), scorer=fuzz.ratio, workers=16).astype(np.float32)
    print(f"fuzz done ({time.time()-t0:.0f}s)", flush=True)
    x = pl.DataFrame({"q": qa, "r": ra, "fz_tcos": r["score"].to_numpy(), "fz_trk": r["rank"].to_numpy().astype(np.int16),
                      "fz_r": fr})
    x = x.sort(["q", "fz_r", "fz_tcos"], descending=[False, True, True]).with_columns(
        fz_rk=(pl.int_range(pl.len()).over("q") + 1).cast(pl.Int16))
    x = x.with_columns(
        fz_b1=pl.col("fz_r").first().over("q"),
        fz_b2=pl.col("fz_r").get(1, null_on_oob=True).over("q").fill_null(0.0),
        fz_b3=pl.col("fz_r").get(2, null_on_oob=True).over("q").fill_null(0.0),
        fz_nbest=(pl.col("fz_r") == pl.col("fz_r").max()).sum().over("q").cast(pl.Int16),
        fz_n90=(pl.col("fz_r") >= 90).sum().over("q").cast(pl.Int16),
        fz_n80=(pl.col("fz_r") >= 80).sum().over("q").cast(pl.Int16))
    x = x.filter(pl.col("fz_rk") <= KEEP)
    x = x.with_columns(fz_marg=pl.when(pl.col("fz_rk") == 1).then(pl.col("fz_r") - pl.col("fz_b2"))
                       .otherwise(pl.col("fz_r") - pl.col("fz_b1")))
    s1ids = s1["entity_id"].to_numpy()
    rids = rc["entity_id"].to_numpy()
    x = x.with_columns(rec_id=pl.Series(rids[x["q"].to_numpy()]), s1_id=pl.Series(s1ids[x["r"].to_numpy()])).drop("q", "r")
    x.write_parquet(OUT + f"fzb_{u}.parquet")
    print(f"{u}: {x.height:,} rows written ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
