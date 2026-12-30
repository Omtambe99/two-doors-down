"""Build the parquet cache of all 7 TSVs and the per-entity ground-truth stats.

Outputs
  data_cache/{train,test}_{s1,s2,s3}.parquet   entity_id, business_name, business_address, country, row_idx
  data_cache/train_gt.parquet                  source1_entity_id, matched_entity_ids, row_idx
  data_cache/train_gt_pairs.parquet            s1_id, rec_id, src ('S2'/'S3')   (long form, 7.64M rows)
  data_cache/train_owner.parquet               rec_id, src, country, owner_s1 (null = orphan)  (all 10.3M train S2/S3)
  eda_outputs/02_gt_entity_stats.parquet       one row per train S1: s1_id, t, n_s2, n_s3, country, row_idx, kind

Parsing: quote-aware (fields may be CSV-quoted inside the TSV), no NA conversion, empty -> "".
Every file is cross-checked cell-by-cell against Python's stdlib csv reader.
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]  # src/prep/<this file> -> project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.datapath import student_resource  # noqa: E402  (organizers' data, any folder layout)

DATA = student_resource(required=True) / "dataset"
CACHE = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
CACHE.mkdir(exist_ok=True)

FILES = {
    "train_s1": DATA / "train" / "train_source1.tsv",
    "train_s2": DATA / "train" / "train_source2.tsv",
    "train_s3": DATA / "train" / "train_source3.tsv",
    "train_gt": DATA / "train" / "train_ground_truth.tsv",
    "test_s1": DATA / "test" / "test_source1.tsv",
    "test_s2": DATA / "test" / "test_source2.tsv",
    "test_s3": DATA / "test" / "test_source3.tsv",
}
EXPECTED_ROWS = {
    "train_s1": 2_206_821, "train_s2": 5_034_616, "train_s3": 5_285_603, "train_gt": 2_206_821,
    "test_s1": 1_732_544, "test_s2": 4_887_273, "test_s3": 5_082_316,
}


def read_polars(path: Path) -> pl.DataFrame:
    df = pl.read_csv(
        path, separator="\t", quote_char='"', infer_schema=False,
        null_values=None, encoding="utf8",
    )
    # polars reads empty fields as null; restore them as "" (the digest check below proves equality)
    df = df.with_columns(pl.all().fill_null(""))
    return df.with_row_index("row_idx")


def stdlib_digest(path: Path):
    """Hash every cell parsed by the stdlib csv module (quote-aware, the reference parse)."""
    h = hashlib.sha256()
    n = 0
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t", quotechar='"', strict=True)
        header = next(r)
        for row in r:
            h.update("\x1f".join(row).encode("utf-8"))
            h.update(b"\x1e")
            n += 1
    return header, n, h.hexdigest()


def polars_digest(df: pl.DataFrame, cols):
    h = hashlib.sha256()
    for row in df.select(cols).iter_rows():
        h.update("\x1f".join(row).encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


def main():
    report = {}
    frames = {}
    for key, path in FILES.items():
        t0 = time.time()
        df = read_polars(path)
        cols = [c for c in df.columns if c != "row_idx"]
        header, n_std, dig_std = stdlib_digest(path)
        dig_pl = polars_digest(df, cols)
        n_null = int(df.select(pl.sum_horizontal(pl.all().is_null())).sum().item())
        ok = (header == cols) and (n_std == df.height) and (dig_std == dig_pl) and df.height == EXPECTED_ROWS[key]
        report[key] = {
            "rows": df.height, "expected": EXPECTED_ROWS[key], "cols": cols,
            "stdlib_rows": n_std, "cell_digest_match": dig_std == dig_pl, "nulls": n_null, "ok": ok,
            "seconds": round(time.time() - t0, 1),
        }
        print(key, report[key], flush=True)
        if not ok:
            sys.exit(f"parse mismatch in {key}")
        df.write_parquet(CACHE / f"{key}.parquet", compression="zstd")
        frames[key] = df

    # ---- NA-name sanity: "NA" must survive as a string
    for key in ("train_s2", "train_s3", "test_s2", "test_s3"):
        report[key]["name_eq_NA"] = int((frames[key]["business_name"] == "NA").sum())
        report[key]["empty_address"] = int((frames[key]["business_address"] == "").sum())

    # ---- ground truth long form
    gt = frames["train_gt"]
    pairs = (
        gt.select(pl.col("source1_entity_id").alias("s1_id"), pl.col("matched_entity_ids"))
        .filter(pl.col("matched_entity_ids") != "")
        .with_columns(pl.col("matched_entity_ids").str.split(","))
        .explode("matched_entity_ids", empty_as_null=True)
        .rename({"matched_entity_ids": "rec_id"})
        .with_columns(pl.col("rec_id").str.slice(0, 2).alias("src"))
    )
    assert pairs["rec_id"].n_unique() == pairs.height, "an S2/S3 id has two owners"
    pairs.write_parquet(CACHE / "train_gt_pairs.parquet", compression="zstd")

    # ---- owner map over every train S2/S3 record (null owner = orphan)
    recs = pl.concat([
        frames["train_s2"].select(pl.col("entity_id").alias("rec_id"), "country").with_columns(pl.lit("S2").alias("src")),
        frames["train_s3"].select(pl.col("entity_id").alias("rec_id"), "country").with_columns(pl.lit("S3").alias("src")),
    ])
    owner = recs.join(pairs.select("rec_id", pl.col("s1_id").alias("owner_s1")), on="rec_id", how="left")
    assert owner.height == recs.height
    n_dangling = pairs.join(recs, on="rec_id", how="anti").height
    assert n_dangling == 0
    owner.write_parquet(CACHE / "train_owner.parquet", compression="zstd")

    # ---- per-entity stats
    s1 = frames["train_s1"].select(pl.col("entity_id").alias("s1_id"), "country", "row_idx")
    cnt = pairs.group_by("s1_id").agg(
        pl.len().alias("t"),
        (pl.col("src") == "S2").sum().alias("n_s2"),
        (pl.col("src") == "S3").sum().alias("n_s3"),
    )
    stats = (
        s1.join(cnt, on="s1_id", how="left")
        .with_columns(pl.col("t", "n_s2", "n_s3").fill_null(0).cast(pl.Int32))
        .with_columns(
            pl.when(pl.col("t") == 0).then(pl.lit("singleton"))
            .when(pl.col("n_s3") == 0).then(pl.lit("s2_only"))
            .when(pl.col("n_s2") == 0).then(pl.lit("s3_only"))
            .otherwise(pl.lit("both")).alias("kind")
        )
        .select("s1_id", "t", "n_s2", "n_s3", "country", "row_idx", "kind")
    )
    assert stats.height == 2_206_821
    stats.write_parquet(OUT / "02_gt_entity_stats.parquet", compression="zstd")

    # ---- cross-check against the prior EDA numbers
    chk = {
        "gt_pairs": pairs.height,
        "gt_pairs_s2": int((pairs["src"] == "S2").sum()),
        "gt_pairs_s3": int((pairs["src"] == "S3").sum()),
        "singleton_pct": round(100 * float((stats["t"] == 0).mean()), 3),
        "mean_t": round(float(stats["t"].mean()), 3),
        "orphans_s2": int(owner.filter((pl.col("src") == "S2") & pl.col("owner_s1").is_null()).height),
        "orphans_s3": int(owner.filter((pl.col("src") == "S3") & pl.col("owner_s1").is_null()).height),
        "cross_country_pairs": int(
            pairs.join(s1.select("s1_id", pl.col("country").alias("c1")), on="s1_id")
            .join(recs.select("rec_id", pl.col("country").alias("c2")), on="rec_id")
            .filter(pl.col("c1") != pl.col("c2")).height
        ),
        "t_dist_pct": {
            int(k): round(100 * v / stats.height, 2)
            for k, v in stats.group_by("t").len().sort("t").iter_rows()
        },
    }
    report["_gt_checks"] = chk
    print(json.dumps(chk, indent=1))
    (OUT / "03_cache_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
