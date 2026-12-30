"""Build THE validation split: test-matched universes x 5 stratified entity folds.

Universe = the S1 table + S2/S3 pool a query is resolved against.
  US_A, US_B : a stratified random half of train-US S1 entities each, with their own S2/S3 records,
               + the records of 11.1% of the OTHER half's entities as unowned "ghost" clusters (donors),
               + an independent 79.3% sample of US orphans (isolated unowned records).
               Reproduces test-US density AND unowned composition (03_split_validate.json: test US has
               0.385 clustered-unowned + 1.928 isolated-unowned records per S1).
  IN         : all train-India S1 entities and all India S2/S3 records (natural density already matches test India;
               test-India clustered-unowned is only ~4% of unowned -> no ghosts).
Folds 0..4 stratified by (universe, t-bucket, kind). Default roles: fold 0 = val, folds 1-4 = train.
`sub` 0..3 is an extra stratified split of fold 0 for fast iteration (sub==0 -> ~25% of val).

Outputs
  eda_outputs/val_split_s1_ids.parquet   s1_id, country, universe, fold, sub, role, t, n_s2, n_s3, kind, donor_to
  eda_outputs/val_split_s1_ids.json      {"meta":..., "val": [...], "train": [...], "universe": {...}}
  data_cache/train_record_universe.parquet  rec_id, src, country, owner_s1, owner_universe, owner_fold, donor_to,
                                            in_US_A, in_US_B, in_IN (pool membership),
                                            status_US_A/US_B/IN in {owned, ghost, orphan, absent}
  eda_outputs/03_split_checks.json       integrity + density-vs-test checks
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]  # src/prep/<this file> -> project root
sys.path.insert(0, str(ROOT))
C = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
SEED = 20260925
K = 5
# From 03_split_validate.json (mixture solve on test US): per test-US S1 there are 0.3847 clustered-unowned
# ("ghost-type") records and 1.9276 isolated orphans. Per half-universe (661,817 S1, 3.459 records per US entity):
DONOR_FRAC = 0.111   # 0.3847 * 661817 / 3.459 / 661816 entities of the other half donate their records as ghosts
ORPHAN_KEEP = 0.793  # 1.9276 * 661817 / 1,608,351 US orphans


def stratified_assign(df: pl.DataFrame, strata: list[str], n_groups: int, seed: int, name: str) -> pl.DataFrame:
    """Shuffle within each stratum, then deal groups round-robin -> exact balance per stratum."""
    rng = np.random.default_rng(seed)
    df = df.with_columns(_r=pl.Series(rng.random(df.height)))
    df = df.sort(strata + ["_r"]).with_columns(
        (pl.int_range(pl.len()).over(strata) % n_groups).cast(pl.Int16).alias(name)
    )
    # rotate the dealing offset per stratum so group 0 doesn't systematically get the remainder
    off = df.select(strata).unique().sort(strata).with_columns(
        _off=pl.Series(rng.integers(0, n_groups, size=df.select(strata).unique().height)).cast(pl.Int16))
    df = df.join(off, on=strata).with_columns(((pl.col(name) + pl.col("_off")) % n_groups).cast(pl.Int16).alias(name))
    return df.drop("_r", "_off")


def main():
    st = pl.read_parquet(OUT / "02_gt_entity_stats.parquet").select("s1_id", "country", "t", "n_s2", "n_s3", "kind")
    st = st.with_columns(tb=pl.col("t").clip(upper_bound=6))

    # ---- universes
    us = stratified_assign(st.filter(pl.col("country") == "US"), ["tb", "kind"], 2, SEED, "half")
    us = us.with_columns(universe=pl.when(pl.col("half") == 0).then(pl.lit("US_A")).otherwise(pl.lit("US_B"))).drop("half")
    ind = st.filter(pl.col("country") == "India").with_columns(universe=pl.lit("IN"))
    assert us.height + ind.height == st.height, "unexpected country label in train"
    sp = pl.concat([us, ind])

    # ---- folds and fast-iteration sub-buckets
    sp = stratified_assign(sp, ["universe", "tb", "kind"], K, SEED + 1, "fold")
    sp = stratified_assign(sp, ["universe", "fold", "tb", "kind"], 4, SEED + 2, "sub")
    sp = sp.with_columns(role=pl.when(pl.col("fold") == 0).then(pl.lit("val")).otherwise(pl.lit("train")))

    # ---- ghost donors: 11.1% of each US half donate their records (as unowned clusters) to the other half's pool.
    # Donors stay ordinary queries in their own universe; only their records are ALSO present, unowned, in the other pool.
    us_sp = sp.filter(pl.col("universe").str.starts_with("US"))
    us_sp = stratified_assign(us_sp, ["universe", "tb", "kind"], 1000, SEED + 3, "_d")
    donors = us_sp.filter(pl.col("_d") < round(DONOR_FRAC * 1000)).select(
        "s1_id", donor_to=pl.when(pl.col("universe") == "US_A").then(pl.lit("US_B")).otherwise(pl.lit("US_A")))
    sp = sp.join(donors, on="s1_id", how="left")
    sp = sp.select("s1_id", "country", "universe", "fold", "sub", "role", "t", "n_s2", "n_s3", "kind", "donor_to").sort("s1_id")
    sp.write_parquet(OUT / "val_split_s1_ids.parquet", compression="zstd")

    # ---- record -> universe membership
    owner = pl.read_parquet(C / "train_owner.parquet").sort("rec_id")
    rec = owner.join(sp.select(pl.col("s1_id").alias("owner_s1"), pl.col("universe").alias("owner_universe"),
                               pl.col("fold").alias("owner_fold"), pl.col("donor_to")), on="owner_s1", how="left")
    rng = np.random.default_rng(SEED + 4)
    rec = rec.with_columns(_ka=pl.Series(rng.random(rec.height) < ORPHAN_KEEP), _kb=pl.Series(rng.random(rec.height) < ORPHAN_KEEP))
    orphan = pl.col("owner_s1").is_null()
    us_orphan = orphan & (pl.col("country") == "US")
    rec = rec.with_columns(
        in_US_A=(pl.col("owner_universe") == "US_A") | (pl.col("donor_to") == "US_A") | (us_orphan & pl.col("_ka")),
        in_US_B=(pl.col("owner_universe") == "US_B") | (pl.col("donor_to") == "US_B") | (us_orphan & pl.col("_kb")),
        in_IN=(pl.col("owner_universe") == "IN") | (orphan & (pl.col("country") == "India")),
    ).with_columns(pl.col("in_US_A", "in_US_B", "in_IN").fill_null(False)).drop("_ka", "_kb")
    # status of the record inside each universe: owned (its owner is a query there) / ghost (owner absent) / orphan / absent
    for u in ("US_A", "US_B", "IN"):
        rec = rec.with_columns(
            pl.when(~pl.col(f"in_{u}")).then(pl.lit("absent"))
            .when(pl.col("owner_universe") == u).then(pl.lit("owned"))
            .when(orphan).then(pl.lit("orphan"))
            .otherwise(pl.lit("ghost")).alias(f"status_{u}"))
    rec.write_parquet(C / "train_record_universe.parquet", compression="zstd")

    # ---- integrity checks
    checks = {"seed": SEED, "k_folds": K, "donor_frac": DONOR_FRAC, "orphan_keep": ORPHAN_KEEP}
    checks["owned_record_owned_in_exactly_one_universe"] = bool(
        rec.filter(~orphan).select(pl.sum_horizontal([(pl.col(f"status_{u}") == "owned").cast(pl.Int8) for u in ("US_A", "US_B", "IN")]) == 1).to_series().all())
    checks["record_universe_matches_owner_country"] = bool(
        rec.filter(~orphan).select(((pl.col("country") == "US") & pl.col("owner_universe").str.starts_with("US"))
                                   | ((pl.col("country") == "India") & (pl.col("owner_universe") == "IN"))).to_series().all())
    checks["no_cross_country_membership"] = bool(rec.filter(pl.col("country") == "India").select(~pl.col("in_US_A") & ~pl.col("in_US_B")).to_series().all()
                                                 and rec.filter(pl.col("country") == "US").select(~pl.col("in_IN")).to_series().all())
    checks["records_in_no_universe"] = int(rec.select(~pl.any_horizontal("in_US_A", "in_US_B", "in_IN")).to_series().sum())
    checks["donor_counts"] = sp.group_by("donor_to").len().sort("donor_to").to_dicts()
    checks["status_counts"] = {u: rec.group_by(f"status_{u}").len().sort(f"status_{u}").to_dicts() for u in ("US_A", "US_B", "IN")}
    checks["s1_unique"] = sp["s1_id"].n_unique() == sp.height == 2_206_821

    tbl = (
        sp.group_by("universe", "fold").agg(
            pl.len().alias("n"), (pl.col("t") == 0).mean().alias("singleton"), pl.col("t").mean().alias("mean_t"),
            (pl.col("kind") == "both").mean().alias("both"))
        .sort("universe", "fold")
    )
    checks["fold_table"] = tbl.to_dicts()
    checks["role_counts"] = sp.group_by("role", "universe").len().sort("role", "universe").to_dicts()
    checks["val_sub0_counts"] = sp.filter((pl.col("role") == "val") & (pl.col("sub") == 0)).group_by("universe").len().sort("universe").to_dicts()

    # universe composition vs test
    test_ref = {"US": {"n_s1": 663106, "n_pool": 3817031}, "India": {"n_s1": 809986, "n_pool": 4717565},
                "France": {"n_s1": 259452, "n_pool": 1434993}}
    comp = {}
    for u, col, c in (("US_A", "in_US_A", "US"), ("US_B", "in_US_B", "US"), ("IN", "in_IN", "India")):
        n_s1 = sp.filter(pl.col("universe") == u).height
        pool = rec.filter(pl.col(col))
        n_orph = pool.filter(pl.col(f"status_{u}") == "orphan").height
        n_ghost = pool.filter(pl.col(f"status_{u}") == "ghost").height
        comp[u] = {"n_s1": n_s1, "n_pool": pool.height, "pool_per_s1": pool.height / n_s1,
                   "unowned_share": (n_orph + n_ghost) / pool.height,
                   "isolated_orphans_per_s1": n_orph / n_s1, "ghost_records_per_s1": n_ghost / n_s1,
                   "test_pool_per_s1": test_ref[c]["n_pool"] / test_ref[c]["n_s1"],
                   "test_unowned_share_est": 1 - 3.461 * test_ref[c]["n_s1"] / test_ref[c]["n_pool"]}
    checks["universe_vs_test"] = comp
    (OUT / "03_split_checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")

    js = {
        "meta": {
            "design": "test-matched universes (US_A/US_B halves + 11.1% cross-half ghost donors + 79.3% US orphan samples; IN natural) x 5 stratified folds",
            "default_roles": "fold 0 = val, folds 1-4 = train; resolve every query ONLY against its own universe",
            "seed": SEED, "files": {"parquet": "eda_outputs/val_split_s1_ids.parquet",
                                     "record_universe": "data_cache/train_record_universe.parquet"},
        },
        "val": sp.filter(pl.col("role") == "val")["s1_id"].to_list(),
        "train": sp.filter(pl.col("role") == "train")["s1_id"].to_list(),
        "universe": {u: sp.filter(pl.col("universe") == u)["s1_id"].to_list() for u in ("US_A", "US_B", "IN")},
    }
    (OUT / "val_split_s1_ids.json").write_text(json.dumps(js), encoding="utf-8")
    print(json.dumps({k: v for k, v in checks.items() if k != "fold_table"}, indent=1, default=str))
    print(tbl)


if __name__ == "__main__":
    main()
