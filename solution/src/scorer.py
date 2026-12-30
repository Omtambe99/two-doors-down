"""Exact entity-level macro F0.5 (the leaderboard metric).

F0.5 per S1 entity in count form: 5k / (t + 4p); singleton scores 1 iff prediction empty.
`macro_f05` is the reference implementation from 01_metric_analysis.md (Appendix A);
`macro_f05_pl` is a vectorised equivalent for millions of pairs, plus a breakdown used everywhere.
"""
import polars as pl


def f05_entity(pred: set, true: set) -> float:
    if not true:
        return 1.0 if not pred else 0.0
    k = len(pred & true)
    return 0.0 if k == 0 else 5 * k / (len(true) + 4 * len(pred))


def macro_f05(pred_map: dict, true_map: dict) -> float:
    return sum(f05_entity(pred_map.get(i, set()), true_map[i]) for i in true_map) / len(true_map)


def per_entity_f05(pred: pl.DataFrame, truth: pl.DataFrame, s1_ids: pl.Series | pl.DataFrame) -> pl.DataFrame:
    """pred/truth: (s1_id, rec_id) pair frames (deduplicated inside). s1_ids: every evaluated S1 entity.

    Returns one row per evaluated entity: s1_id, t, p, k, f. Predictions for entities outside s1_ids are ignored.
    """
    ids = (s1_ids.to_frame("s1_id") if isinstance(s1_ids, pl.Series) else s1_ids.select("s1_id")).unique()
    pred = pred.select("s1_id", "rec_id").unique().join(ids, on="s1_id", how="semi")
    truth = truth.select("s1_id", "rec_id").unique().join(ids, on="s1_id", how="semi")
    t = truth.group_by("s1_id").len("t")
    p = pred.group_by("s1_id").len("p")
    k = pred.join(truth, on=["s1_id", "rec_id"], how="inner").group_by("s1_id").len("k")
    df = (
        ids.join(t, on="s1_id", how="left").join(p, on="s1_id", how="left").join(k, on="s1_id", how="left")
        .with_columns(pl.col("t", "p", "k").fill_null(0).cast(pl.Int64))
    )
    return df.with_columns(
        f=pl.when(pl.col("t") == 0)
        .then((pl.col("p") == 0).cast(pl.Float64))
        .when(pl.col("k") == 0)
        .then(0.0)
        .otherwise(5 * pl.col("k") / (pl.col("t") + 4 * pl.col("p")))
    )


def macro_f05_pl(pred: pl.DataFrame, truth: pl.DataFrame, s1_ids) -> float:
    return float(per_entity_f05(pred, truth, s1_ids)["f"].mean())


def breakdown(per_ent: pl.DataFrame, by: pl.DataFrame | None = None) -> pl.DataFrame:
    """Loss decomposition (01_metric_analysis §6): singletons kept clean, non-singletons left empty, F on committed."""
    df = per_ent if by is None else per_ent.join(by, on="s1_id", how="left")
    keys = [c for c in (by.columns if by is not None else []) if c != "s1_id"]
    agg = [
        pl.len().alias("n"),
        pl.col("f").mean().alias("macro_f05"),
        (pl.col("t") == 0).mean().alias("singleton_rate"),
        ((pl.col("t") == 0) & (pl.col("p") == 0)).sum().alias("_sing_clean"),
        (pl.col("t") == 0).sum().alias("_sing"),
        ((pl.col("t") > 0) & (pl.col("p") == 0)).sum().alias("_ns_empty"),
        (pl.col("t") > 0).sum().alias("_ns"),
        pl.col("f").filter((pl.col("t") > 0) & (pl.col("p") > 0)).mean().alias("F_committed_nonsingletons"),
        (pl.col("k").sum() / pl.col("p").sum()).alias("pair_precision"),
        (pl.col("k").sum() / pl.col("t").sum()).alias("pair_recall"),
    ]
    out = (df.group_by(keys) if keys else df.group_by(pl.lit("all").alias("group"))).agg(agg)
    return out.with_columns(
        singletons_kept_empty=pl.col("_sing_clean") / pl.col("_sing"),
        nonsingletons_left_empty=pl.col("_ns_empty") / pl.col("_ns"),
    ).drop("_sing_clean", "_sing", "_ns_empty", "_ns")


if __name__ == "__main__":
    import random

    random.seed(0)
    true_map, pred_map, tp, pp = {}, {}, [], []
    for i in range(20000):
        s = f"S1-{i}"
        t = set(f"S2-{i}-{j}" for j in range(random.choice([0, 0, 1, 2, 3, 4, 6])))
        pool = list(t) + [f"S3-x{i}-{j}" for j in range(4)]
        p = set(random.sample(pool, random.randint(0, min(len(pool), 5))))
        true_map[s], pred_map[s] = t, p
        tp += [(s, r) for r in t]
        pp += [(s, r) for r in p]
    ref = macro_f05(pred_map, true_map)
    fast = macro_f05_pl(pl.DataFrame(pp, schema=["s1_id", "rec_id"], orient="row"),
                        pl.DataFrame(tp, schema=["s1_id", "rec_id"], orient="row"), pl.Series(list(true_map)))
    assert abs(ref - fast) < 1e-12, (ref, fast)
    assert f05_entity({"a", "b", "c"}, {"a", "c"}) == 5 * 2 / (2 + 12)  # worked example = 0.714
    print("scorer ok", round(ref, 6), round(fast, 6))
