"""Validation-split helpers (see eda_outputs/03_validation_and_decisions.md, Part 1).

Rule: a query S1 entity is resolved ONLY against its own universe (S1 table + S2/S3 pool).
  US_A / US_B : half of train-US S1 each + their own records
                + records of 11.1% of the other half's entities as unowned clusters ("ghost", donor_to)
                + an independent 79.3% sample of US orphans            -> matches test-US density and unowned mix
  IN          : all train-India S1 + all India records                   -> natural density already matches test India
Record status inside a universe (record_universe().status_<U>): owned / ghost / orphan / absent.
Truth is keyed by s1_id, so ghost records are automatically negatives for every query of the universe they visit.
Roles: fold 0 = val, folds 1-4 = train. For fast iteration use val & sub == 0 (~110K entities).
Never build features that identify a record or its label (record-ID target encoding, "was this record matched in
training"): ghost and orphan records are shared across roles, so such features would leak.
"""
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
UNIVERSES = ("US_A", "US_B", "IN")


def load_split() -> pl.DataFrame:
    """s1_id, country, universe, fold, sub, role, t, n_s2, n_s3, kind"""
    return pl.read_parquet(OUT / "val_split_s1_ids.parquet")


def record_universe() -> pl.DataFrame:
    """rec_id, src, country, owner_s1, owner_universe, owner_fold, donor_to, in_US_A, in_US_B, in_IN,
    status_US_A, status_US_B, status_IN"""
    return pl.read_parquet(CACHE / "train_record_universe.parquet")


def universe_s1(universe: str, columns=None) -> pl.DataFrame:
    """Train S1 records (entity_id, business_name, business_address, country, row_idx) of one universe."""
    ids = load_split().filter(pl.col("universe") == universe).select(pl.col("s1_id").alias("entity_id"))
    return pl.read_parquet(CACHE / "train_s1.parquet", columns=columns).join(ids, on="entity_id", how="semi")


def universe_pool(universe: str, columns=None) -> pl.DataFrame:
    """Train S2+S3 records of one universe, with a `src` column ('S2'/'S3')."""
    ids = record_universe().filter(pl.col(f"in_{universe}")).select(pl.col("rec_id").alias("entity_id"))
    frames = [
        pl.read_parquet(CACHE / f"train_{s}.parquet", columns=columns).join(ids, on="entity_id", how="semi")
        .with_columns(src=pl.lit(s.upper()))
        for s in ("s2", "s3")
    ]
    return pl.concat(frames)


def truth_pairs(s1_ids=None) -> pl.DataFrame:
    """Ground-truth (s1_id, rec_id, src) pairs, optionally restricted to some S1 ids."""
    p = pl.read_parquet(CACHE / "train_gt_pairs.parquet")
    if s1_ids is not None:
        ids = s1_ids.to_frame("s1_id") if isinstance(s1_ids, pl.Series) else s1_ids.select("s1_id")
        p = p.join(ids, on="s1_id", how="semi")
    return p


def restrict_to_universe(cands: pl.DataFrame) -> pl.DataFrame:
    """Drop candidate pairs (s1_id, rec_id, ...) whose record is not in the query's universe.

    Use after blocking against a whole-country index; for top-K methods over-fetch (e.g. 2K) before restricting.
    """
    sp = load_split().select("s1_id", "universe")
    ru = record_universe().select("rec_id", "in_US_A", "in_US_B", "in_IN")
    x = cands.join(sp, on="s1_id", how="left").join(ru, on="rec_id", how="left")
    keep = (
        ((pl.col("universe") == "US_A") & pl.col("in_US_A"))
        | ((pl.col("universe") == "US_B") & pl.col("in_US_B"))
        | ((pl.col("universe") == "IN") & pl.col("in_IN"))
    )
    return x.filter(keep.fill_null(False)).drop("universe", "in_US_A", "in_US_B", "in_IN")
