"""BM_A v3 add-on features (label-free, identical code for val/train universes and test countries), appended to an
existing pf_<u>.parquet (from rb_feats.py) and written to RB_OUT:
  S1-side proposal context : rb_s1rk (rank of rb_cos among the S1's proposals, 1 = best), rb_s1max (best proposal cos of
                             the S1), rb_s1gap (= rb_s1max - rb_cos), rb_s1n_src (# proposals of the S1 from the same source)
  S1-side pre-pruner context by source (rows with pp >= 0.003, like recovery/B1):
                             s1_pp_same / s1_pp_oth = max pp of the S1's union pairs from the proposal record's source /
                             the other source (0 if none), s1_n_same = # of those same-source pairs with pp >= 0.03
  python rb_feats2.py <src_dir> <u>      (u = IN|US_A|US_B|test_US|test_India)
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os
import sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
import polars as pl  # noqa: E402

D = _TM_ROOT + "/ber_stage3/data/"
O = os.environ.get("RB_OUT", _TM_ROOT + "/bmiss/BM_A/v3/")
K = ["s1_id", "rec_id"]


def main(src, u):
    p = pl.read_parquet(src + f"pf_{u}.parquet")
    p = p.with_columns(src=pl.col("rec_id").str.slice(0, 2))
    p = p.with_columns(
        rb_s1rk=pl.col("rb_cos").rank("ordinal", descending=True).over("s1_id").cast(pl.Int16),
        rb_s1max=pl.col("rb_cos").max().over("s1_id"),
        rb_s1n_src=pl.len().over("s1_id", "src").cast(pl.Int16))
    p = p.with_columns(rb_s1gap=pl.col("rb_s1max") - pl.col("rb_cos"))
    if u.startswith("test_"):
        pp = pl.read_parquet(D + f"prepruner/pp_test/pp_test_{u[5:]}.parquet", columns=K + ["pp"])
    else:
        pp = pl.read_parquet(D + f"prepruner/pre_pruner_val_train/pp_{u}.parquet", columns=K + ["pp"])
    pp = pp.join(p.select("s1_id").unique(), on="s1_id", how="semi").filter(pl.col("pp") >= 0.003) \
        .with_columns(src=pl.col("rec_id").str.slice(0, 2))
    g = pp.group_by("s1_id", "src").agg(mx=pl.col("pp").max(), n3=(pl.col("pp") >= 0.03).sum().cast(pl.Int16))
    same = g.rename({"mx": "s1_pp_same", "n3": "s1_n_same"})
    oth = g.select("s1_id", pl.when(pl.col("src") == "S2").then(pl.lit("S3")).otherwise(pl.lit("S2")).alias("src"),
                   pl.col("mx").alias("s1_pp_oth"))
    p = p.join(same, on=["s1_id", "src"], how="left").join(oth, on=["s1_id", "src"], how="left").with_columns(
        pl.col("s1_pp_same", "s1_pp_oth").fill_null(0.0), pl.col("s1_n_same").fill_null(0), src=(pl.col("src") == "S3").cast(pl.Int8))
    p = p.rename({"src": "rb_src3"})
    p.write_parquet(O + f"pf_{u}.parquet")
    print(u, p.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
