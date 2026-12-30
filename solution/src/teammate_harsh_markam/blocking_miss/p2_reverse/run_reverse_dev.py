"""M6 dev: reverse competition features + reverse-retrieved extra candidates, then rebuild dev feature table.
Writes data_cache/p2/rev_<U>.parquet and feats_dev.parquet (overwritten; the old one is kept as feats_dev_norv.parquet).
Run: .venv/Scripts/python.exe -m p2.run_reverse_dev   (then re-run run_stage1_dev --no-build and run_stage2_dev)
"""
import shutil

import polars as pl

from p2 import features, reverse
from p2.common import WORK, LOGS, Timer
from p2.world import load_universe, ceiling

RV_ADD_RANK = 3


def main():
    T = Timer(LOGS / "p2_reverse_dev.log")
    if not (WORK / "feats_dev_norv.parquet").exists():
        shutil.copy(WORK / "feats_dev.parquet", WORK / "feats_dev_norv.parquet")
    old = pl.read_parquet(WORK / "feats_dev_norv.parquet")
    parts = []
    for u in ["US_A", "US_B", "IN"]:
        s1, pool, truth = load_universe(u)
        rev = reverse.reverse_topk(s1, pool, log=T.log)
        rev.write_parquet(WORK / f"rev_{u}.parquet")
        fu = old.filter(pl.col("universe") == u)
        qset = fu.select("query_id").unique()
        # extra candidates: reverse pairs (rank <= RV_ADD_RANK) for dev queries that blocking did not return
        extra = (rev.filter(pl.col("rv_rank") <= RV_ADD_RANK).join(qset, on="query_id", how="semi")
                    .join(fu.select("query_id", "cand_id"), on=["query_id", "cand_id"], how="anti")
                    .select("query_id", "cand_id"))
        c_old = pl.read_parquet(WORK / f"cands_dev_{u}.parquet").select("query_id", "cand_id", "m5", "m4", "m0", "m6", "m2")
        c_new = extra.with_columns([pl.lit(None, dtype=pl.Float32).alias(m) for m in ["m5", "m4", "m0", "m6", "m2"]])
        cands = pl.concat([c_old, c_new])
        val_q = s1.filter((pl.col("fold") == 0) & (pl.col("sub") == 0))
        before = ceiling(c_old.join(val_q.select("query_id"), on="query_id", how="semi"), val_q, truth)
        after = ceiling(cands.join(val_q.select("query_id"), on="query_id", how="semi"), val_q, truth)
        T.log(f"{u}: +{extra.height:,} reverse-only candidates | val ceiling {before['ceiling']} -> {after['ceiling']} "
              f"| pair recall {before['pair_recall']} -> {after['pair_recall']}")
        cands = cands.with_columns(pl.col("m5").is_null().alias("rv_only"))
        st = features.world_stats(s1, pool)
        f = features.featurize(cands, s1, pool, st)   # recomputes context features over the enlarged candidate sets
        f = reverse.rev_features(f, rev)
        f = f.join(truth.with_columns(pl.lit(1, dtype=pl.Int8).alias("y")), on=["query_id", "cand_id"], how="left").with_columns(pl.col("y").fill_null(0))
        f = f.join(s1.select("query_id", "fold", "sub", "t"), on="query_id").with_columns(pl.lit(u).alias("universe"))
        parts.append(f)
        T.log(f"{u}: features {f.shape}, pos {f['y'].sum():,}")
    df = pl.concat(parts, how="vertical_relaxed")
    df.write_parquet(WORK / "feats_dev.parquet")
    T.log("feats_dev.parquet rewritten with reverse features")


if __name__ == "__main__":
    main()
