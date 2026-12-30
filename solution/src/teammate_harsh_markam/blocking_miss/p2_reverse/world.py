"""Load a 'world' (S1 table + record pool [+ truth]) for a validation universe or a test country."""
import polars as pl

from p2.common import DATA, WORK

NORM_COLS = ["n_indic", "n_oov", "n_acr", "n_lat", "n_core", "n_key", "n_nospace", "n_alt", "n_legal", "n_init",
             "n_init_all", "a_text", "a_words", "a_nums", "a_house", "a_street", "a_state", "a_empty"]


def truth_pairs() -> pl.DataFrame:
    gt = pl.read_parquet(DATA / "train_gt.parquet")
    return (gt.select(pl.col("source1_entity_id").alias("query_id"), pl.col("matched_entity_ids").str.split(",").alias("cand_id"))
              .explode("cand_id").filter(pl.col("cand_id") != ""))


def load_universe(u: str):
    split = pl.read_parquet(WORK / "split_s1.parquet").filter(pl.col("universe") == u)
    s1 = (pl.read_parquet(WORK / "norm_train_s1.parquet").join(split.select("entity_id", "fold", "sub", "t", "kind"), on="entity_id")
            .rename({"entity_id": "query_id"}))
    flag = {"US_A": "in_US_A", "US_B": "in_US_B", "IN": "in_IN"}[u]
    recs = pl.read_parquet(WORK / "split_records.parquet", columns=["entity_id", "source", flag]).filter(pl.col(flag))
    pool = pl.concat([pl.read_parquet(WORK / f"norm_train_{s}.parquet").join(pl.read_parquet(WORK / f"noise_train_{s}.parquet"), on="entity_id")
                      for s in ["s2", "s3"]]).join(recs.select("entity_id", "source"), on="entity_id").rename({"entity_id": "cand_id"})
    truth = truth_pairs().join(s1.select("query_id"), on="query_id", how="semi")
    return s1, pool, truth


def load_test_country(c: str):
    s1 = pl.read_parquet(WORK / "norm_test_s1.parquet").filter(pl.col("country") == c).rename({"entity_id": "query_id"})
    pool = pl.concat([pl.read_parquet(WORK / f"norm_test_{s}.parquet").join(pl.read_parquet(WORK / f"noise_test_{s}.parquet"), on="entity_id")
                      .with_columns(pl.lit(s.upper()).alias("source")) for s in ["s2", "s3"]]).filter(pl.col("country") == c).rename({"entity_id": "cand_id"})
    return s1, pool


def ceiling(cands: pl.DataFrame, queries: pl.DataFrame, truth: pl.DataFrame) -> dict:
    """Oracle macro-F0.5 of a candidate set: queries (query_id, t)."""
    hit = cands.select("query_id", "cand_id").join(truth, on=["query_id", "cand_id"], how="semi").group_by("query_id").len().rename({"len": "r"})
    n = cands.group_by("query_id").len().rename({"len": "nc"})
    q = queries.select("query_id", "t").join(hit, on="query_id", how="left").join(n, on="query_id", how="left").with_columns(
        pl.col("r").fill_null(0), pl.col("nc").fill_null(0))
    f = pl.when(pl.col("t") == 0).then(1.0).when(pl.col("r") == 0).then(0.0).otherwise(5 * pl.col("r") / (pl.col("t") + 4 * pl.col("r")))
    q = q.with_columns(f.alias("f"))
    ns = q.filter(pl.col("t") > 0)
    return dict(n=q.height, ceiling=round(float(q["f"].mean()), 5),
                pair_recall=round(float(ns["r"].sum() / ns["t"].sum()), 5),
                hit_rate=round(float((ns["r"] > 0).mean()), 5),
                cand_mean=round(float(q["nc"].mean()), 1), cand_p95=float(q["nc"].quantile(0.95)))
