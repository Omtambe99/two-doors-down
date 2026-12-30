"""CE-model scores restricted to proposals whose no-CE score rn >= 0.001 (the test CE-scoring prefilter), plus a blend.
  python rb_prefilter.py val|test   -> rbp_val_cef.parquet / rbp_test_cef_<c>.parquet (and _blend)"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os
import sys
import polars as pl
O = os.environ.get("RB_OUT", _TM_ROOT + "/bmiss/BM_A/")
K = ["s1_id", "rec_id"]
RN = 0.001
if sys.argv[1] == "val":
    n = pl.read_parquet(O + "rbp_val_noce.parquet").rename({"rbp": "rn"})
    c = pl.read_parquet(O + "rbp_val_ce.parquet", columns=K + ["rbp"])
    x = n.join(c, on=K).filter(pl.col("rn") >= RN)
    x.drop("rn").write_parquet(O + "rbp_val_cef.parquet")
    x.with_columns(rbp=(pl.col("rbp") + pl.col("rn")) / 2).drop("rn").write_parquet(O + "rbp_val_blend.parquet")
    print(x.height, x["y"].sum())
else:
    for ct in ("US", "India"):
        n = pl.read_parquet(O + f"rbp_test_noce_{ct}.parquet").rename({"rbp": "rn"})
        c = pl.read_parquet(O + f"rbp_test_ce_{ct}.parquet", columns=K + ["rbp"])
        x = n.filter(pl.col("rn") >= RN).join(c, on=K, how="left")
        assert x["rbp"].null_count() == 0
        x.drop("rn").write_parquet(O + f"rbp_test_cef_{ct}.parquet")
        x.with_columns(rbp=(pl.col("rbp") + pl.col("rn")) / 2).drop("rn").write_parquet(O + f"rbp_test_blend_{ct}.parquet")
        print(ct, x.height)
