"""BM_B step 1b: reverse RARE-HOUSE-TOKEN blocking (India; identical code for the IN universe and test_India).

Raw business_address tokens (upper-case, '#' and ',' -> space, split on spaces, strip .:;()'" and a leading NO / H.NO
prefix) that contain a digit, have >= 3 chars and contain '-' or '/' or >= 3 consecutive digits ("house tokens").
A (record, S1) pair is proposed when they share a house token that appears in <= DFMAX S1 addresses of the universe.
Context: hk_mdf (min S1-df of the shared tokens), hk_nt (# shared tokens), hk_nrt (# rare tokens of the record),
hk_ncand (# S1s proposed for the record), hk_rdf (# pool records holding the rarest shared token).
  python hk_block.py IN|test_India   -> hkb_<u>.parquet
"""
from __future__ import annotations
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os, sys, time
os.environ.setdefault("POLARS_MAX_THREADS", "8")
import polars as pl

D = _TM_ROOT + "/ber_stage3/data/"
RAW = _TM_ROOT + "/ce_run/data_cache/"
OUT = os.environ.get("FZ_OUT", _TM_ROOT + "/bmiss/BM_B/fz/")
DFMAX = int(os.environ.get("HK_DFMAX", "3"))


def toks(df: pl.DataFrame, idc: str) -> pl.DataFrame:
    return (df.select(pl.col(idc), pl.col("business_address").fill_null("").str.to_uppercase()
                      .str.replace_all(r"[#,]", " ").str.split(" ").alias("t"))
            .explode("t").with_columns(pl.col("t").str.strip_chars(".:;()'\"").str.replace(r"^(NO|H\.?NO|NO\.)[-.]?", ""))
            .filter(pl.col("t").str.contains(r"\d") & (pl.col("t").str.len_chars() >= 3)
                    & (pl.col("t").str.contains(r"[-/]") | pl.col("t").str.contains(r"\d{3,}")))
            .unique())


def sets(u):
    if u == "test_India":
        s1 = pl.read_parquet(RAW + "test_s1.parquet", columns=["entity_id", "business_address", "country"]).filter(pl.col("country") == "India")
        rc = pl.concat([pl.read_parquet(RAW + f"test_s{k}.parquet", columns=["entity_id", "business_address", "country"]) for k in (2, 3)]) \
            .filter(pl.col("country") == "India")
        return s1.drop("country"), rc.drop("country")
    assert u == "IN"
    spl = pl.read_parquet(D + "val_split_s1_ids.parquet", columns=["s1_id", "universe"]).filter(pl.col("universe") == "IN")
    s1 = pl.read_parquet(RAW + "train_s1.parquet", columns=["entity_id", "business_address"]).join(
        spl.select(pl.col("s1_id").alias("entity_id")), on="entity_id", how="semi")
    rc = pl.concat([pl.read_parquet(RAW + f"train_s{k}.parquet", columns=["entity_id", "business_address", "country"]) for k in (2, 3)]) \
        .filter(pl.col("country") == "India").drop("country")
    return s1, rc


def main(u):
    t0 = time.time()
    s1, rc = sets(u)
    print(f"{u}: S1 {s1.height:,} records {rc.height:,}", flush=True)
    st = toks(s1, "entity_id").rename({"entity_id": "s1_id"})
    df = st.group_by("t").len().rename({"len": "sdf"}).filter(pl.col("sdf") <= DFMAX)
    st = st.join(df, on="t")
    rt = toks(rc, "entity_id").rename({"entity_id": "rec_id"}).join(df, on="t")
    rdf = rt.group_by("t").len().rename({"len": "rdf"})
    rt = rt.join(rdf, on="t").with_columns(hk_nrt=pl.len().over("rec_id").cast(pl.Int16))
    c = rt.join(st.drop("sdf"), on="t")
    x = c.group_by("rec_id", "s1_id").agg(hk_mdf=pl.col("sdf").min().cast(pl.Int8), hk_nt=pl.len().cast(pl.Int16),
                                          hk_nrt=pl.col("hk_nrt").first(), hk_rdf=pl.col("rdf").min().cast(pl.Int32))
    x = x.with_columns(hk_ncand=pl.len().over("rec_id").cast(pl.Int16))
    x.write_parquet(OUT + f"hkb_{u}.parquet")
    print(f"{u}: {x.height:,} pairs ({x['rec_id'].n_unique():,} records)  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
