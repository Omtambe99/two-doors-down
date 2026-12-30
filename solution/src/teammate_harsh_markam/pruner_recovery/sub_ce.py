"""B1: CE logits are pair-level (no context) -> reuse R1's out-of-fold MiniLM scores for the B1 extras (subset of R1's
pp>=0.001 extras).  ce_val: ce1, ce2 (model_fold1/2, both OOF for fold 0); ce_tr: fold-1 rows model_fold1, fold-2 rows model_fold2."""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import polars as pl
R1 = _TM_ROOT + "/recovery/R1/"
B1 = _TM_ROOT + "/recovery/B1/"
K = ["s1_id", "rec_id"]
v = pl.read_parquet(B1 + "extras_val.parquet", columns=K)
t = pl.read_parquet(B1 + "extras_tr.parquet", columns=K + ["fold"]).filter(pl.col("fold").is_in([1, 2]))
cv = v.join(pl.read_parquet(R1 + "ce_val.parquet"), on=K, how="left")
ct = t.join(pl.read_parquet(R1 + "ce_tr.parquet"), on=K, how="left")
print("val", v.height, "missing ce1", cv["ce1"].null_count(), "ce2", cv["ce2"].null_count())
print("tr folds1-2", t.height, "missing ce", ct["ce"].null_count())
assert cv["ce1"].null_count() == 0 and cv["ce2"].null_count() == 0 and ct["ce"].null_count() == 0
cv.write_parquet(B1 + "ce_val.parquet")
ct.select(K + ["ce"]).write_parquet(B1 + "ce_tr.parquet")
