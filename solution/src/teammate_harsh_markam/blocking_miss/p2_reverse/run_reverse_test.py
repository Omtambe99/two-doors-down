"""Test-side reverse competition: rev_test_<c>.parquet + candidates augmented with reverse top-3 pairs.
Run: .venv/Scripts/python.exe -m p2.run_reverse_test [US,India,France]
"""
import sys

import polars as pl

from p2 import reverse
from p2.common import WORK, LOGS, Timer
from p2.run_reverse_dev import RV_ADD_RANK
from p2.world import load_test_country


def main(countries):
    T = Timer(LOGS / "p2_reverse_test.log")
    for c in countries:
        s1, pool = load_test_country(c)
        rev = reverse.reverse_topk(s1, pool, log=T.log)
        rev.write_parquet(WORK / f"rev_test_{c}.parquet")
        cands = pl.read_parquet(WORK / f"cands_full_test_{c}.parquet")
        extra = (rev.filter(pl.col("rv_rank") <= RV_ADD_RANK).select("query_id", "cand_id")
                    .join(cands.select("query_id", "cand_id"), on=["query_id", "cand_id"], how="anti"))
        extra = extra.with_columns([pl.lit(None, dtype=pl.Float32).alias(m) for m in ["m5", "m4", "m0", "m6", "m2"]])
        aug = pl.concat([cands.select("query_id", "cand_id", "m5", "m4", "m0", "m6", "m2"), extra.select("query_id", "cand_id", "m5", "m4", "m0", "m6", "m2")])
        aug.write_parquet(WORK / f"cands_full_test_{c}_rv.parquet")
        T.log(f"{c}: +{extra.height:,} reverse-only candidates -> {aug.height:,} total ({aug.height / s1.height:.1f}/S1)")


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["US", "India", "France"])
