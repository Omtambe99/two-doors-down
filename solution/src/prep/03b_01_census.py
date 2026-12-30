"""03b step 1 - census of Indic-script names/addresses in S2/S3 India (train + test).

Outputs
  eda_outputs/03b_work/indic_records.parquet : every S2/S3 India record (train+test) whose NAME or ADDRESS has Indic
      script: split, src, rec_id, business_name, business_address, name_script, name_kind, addr_script,
      owner_s1, owner_role, owner_universe (train only; null for test/orphans)
  eda_outputs/03b_census.json                 : counts per split x src x script x kind
"""
import json
import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
WORK = OUT / "03b_work"
WORK.mkdir(exist_ok=True)

SCRIPTS = {  # Unicode blocks, all ISCII-parallel
    "Devanagari": ("ऀ", "ॿ"),
    "Bengali": ("ঀ", "৿"),
    "Gurmukhi": ("਀", "੿"),
    "Gujarati": ("઀", "૿"),
    "Oriya": ("଀", "୿"),
    "Tamil": ("஀", "௿"),
    "Telugu": ("ఀ", "౿"),
    "Kannada": ("ಀ", "೿"),
    "Malayalam": ("ഀ", "ൿ"),
}


def script_expr(col: str) -> pl.Expr:
    """Name of the (first, dominant) Indic script present in col, or null. Also 'multi' if >1 Indic script."""
    flags = [pl.col(col).str.contains(f"[{lo}-{hi}]").alias(s) for s, (lo, hi) in SCRIPTS.items()]
    n = pl.sum_horizontal([f.cast(pl.Int8) for f in flags])
    first = pl.coalesce([pl.when(f).then(pl.lit(s)) for s, f in zip(SCRIPTS, flags)])
    return pl.when(n == 0).then(None).when(n == 1).then(first).otherwise(pl.lit("multi"))


def main():
    owner = pl.read_parquet(CACHE / "train_record_universe.parquet",
                            columns=["rec_id", "owner_s1", "owner_universe"])
    split = pl.read_parquet(OUT / "val_split_s1_ids.parquet", columns=["s1_id", "role"])
    owner = owner.join(split.rename({"s1_id": "owner_s1", "role": "owner_role"}), on="owner_s1", how="left")
    frames, census = [], []
    for sp in ("train", "test"):
        for src in ("s2", "s3"):
            df = (pl.scan_parquet(CACHE / f"{sp}_{src}.parquet")
                  .filter(pl.col("country") == "India")
                  .select(pl.col("entity_id").alias("rec_id"), "business_name", "business_address")
                  .with_columns(name_script=script_expr("business_name"), addr_script=script_expr("business_address"),
                                has_latin=pl.col("business_name").str.contains(r"[A-Za-z]"))
                  .with_columns(name_kind=pl.when(pl.col("name_script").is_null()).then(pl.lit("latin"))
                                .when(pl.col("has_latin")).then(pl.lit("mixed")).otherwise(pl.lit("indic_only")))
                  .drop("has_latin")
                  .collect())
            n = df.height
            c = df.group_by("name_script", "name_kind").len().with_columns(split=pl.lit(sp), src=pl.lit(src.upper()),
                                                                           n_total=pl.lit(n))
            census.append(c)
            ca = df.group_by("addr_script").len().with_columns(split=pl.lit(sp), src=pl.lit(src.upper()))
            census.append(ca.rename({"addr_script": "name_script"}).with_columns(name_kind=pl.lit("ADDRESS"),
                                                                                  n_total=pl.lit(n)).select(c.columns))
            keep = df.filter(pl.col("name_script").is_not_null() | pl.col("addr_script").is_not_null())
            keep = keep.with_columns(split=pl.lit(sp), src=pl.lit(src.upper()))
            if sp == "train":
                keep = keep.join(owner, on="rec_id", how="left")
            else:
                keep = keep.with_columns(owner_s1=pl.lit(None, pl.String), owner_universe=pl.lit(None, pl.String),
                                         owner_role=pl.lit(None, pl.String))
            frames.append(keep)
    rec = pl.concat(frames, how="diagonal_relaxed")
    rec.write_parquet(WORK / "indic_records.parquet")
    cen = pl.concat(census).with_columns(pct=(100 * pl.col("len") / pl.col("n_total")).round(3))
    cen = cen.sort("split", "src", "name_kind", "len", descending=[False, False, False, True])
    cen.write_csv(OUT / "03b_census.csv")
    # compact console summary
    s = (cen.filter(pl.col("name_kind") != "ADDRESS").group_by("split", "src", "name_kind")
         .agg(pl.col("len").sum(), pl.col("n_total").first()).with_columns(pct=(100 * pl.col("len") / pl.col("n_total")).round(2))
         .sort("split", "src", "name_kind"))
    print(s)
    print("indic records saved:", rec.height)


if __name__ == "__main__":
    main()
