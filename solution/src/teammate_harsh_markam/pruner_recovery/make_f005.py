"""B1: text-only filter -> keep extras with rn >= 0.05 (rn = rec_noce prediction); rp from the CE recovery model."""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import polars as pl
B1 = _TM_ROOT + "/recovery/B1/"
K = ["s1_id", "rec_id"]
rn = pl.read_parquet(B1 + "rp_val_noce.parquet").select(K + [pl.col("rp").alias("rn")])
x = pl.read_parquet(B1 + "rp_val_ce_cv.parquet").join(rn, on=K, how="left")
assert x["rn"].null_count() == 0
f = x.filter(pl.col("rn") >= 0.05)
print("all extras", x.height, "true", x["y"].sum(), "| rn>=0.05:", f.height, f"(+{f.height/441372:.3f}/S1)", "true", f["y"].sum(),
      "| true lost by filter", x["y"].sum() - f["y"].sum(), "| true with rp>=0.5 lost:", x.filter((pl.col('rn') < 0.05) & (pl.col('rp') >= 0.5))['y'].sum())
for c in ("US", "India"):
    print(c, f.filter(pl.col("country") == c).height)
f.drop("rn").write_parquet(B1 + "rp_val_ce_cv_f005.parquet")
f.write_parquet(B1 + "rp_val_ce_cv_f005_rn.parquet")
