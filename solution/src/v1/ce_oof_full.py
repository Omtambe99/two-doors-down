"""Cross-encoder `ce` table for the t03full matcher (all 1.76M training queries) -> the V12_EXTRA hook of
src/baseline_v12full.py.

  python -m src.v1.ce_oof_full        # -> data_cache/ce/ce_extra_full.parquet (s1_id, rec_id, ce, ce_gap_q)

Rows:
  train  every kept training pair of data_cache/v1/p/op_t03full/train_rows_<U>.parquet (folds 1-4).  Pairs already
         in data_cache/ce/ce_oof.parquet (v1's 400K queries) keep that OUT-OF-FOLD score; the others are scored by
         the fold model of their own fold (data_cache/ce/model_fold{k}: trained on folds != k), so every training
         ce is out-of-fold.
  val    data_cache/ce/ce_val.parquet (full model; fold 0 never trained on).
  test   data_cache/ce/ce_test_{US,India,France}.parquet (full model).
ce_gap_q = max ce among the query's kept pairs minus the pair's ce (same definition as src/baseline_v12.ce_table).
Checks: the kept pairs of v1's 400K queries in train_rows equal ce_oof's pairs; no (s1_id, rec_id) duplicate across
the three parts; no null / NaN ce.
"""
from __future__ import annotations

from src.v1 import ce_features as CEF  # noqa: I001  (thread / HF env first)

import gc  # noqa: E402

import polars as pl  # noqa: E402

CE, CACHE = CEF.CE, CEF.CACHE
DR = CACHE / "v1" / "p" / "op_t03full"
K = ["s1_id", "rec_id"]


def main():
    with CEF.Run("python -m src.v1.ce_oof_full: OOF ce for every kept training pair of t03full (fold models by fold) + "
                 "val + test ce -> data_cache/ce/ce_extra_full.parquet (ce, ce_gap_q)") as r:
        tr = pl.concat([pl.read_parquet(DR / f"train_rows_{U}.parquet", columns=K + ["fold"])
                        for U in ("US_A", "US_B", "IN")])
        old = pl.read_parquet(CE / "ce_oof.parquet", columns=K + ["fold", "ce"])
        q_old = old.select("s1_id").unique()
        tr_oldq = tr.join(q_old, on="s1_id", how="semi")
        only_tr = tr_oldq.join(old, on=K, how="anti").height
        only_old = old.join(tr_oldq, on=K, how="anti").height
        assert only_tr == 0 and only_old == 0, f"kept pairs differ on v1's queries: {only_tr} / {only_old}"
        new = tr.join(q_old, on="s1_id", how="anti")
        r.nums.update(train_pairs=tr.height, reused=old.height, to_score=new.height)
        frames = CEF.text_frames("train")
        parts = [old.select(K + ["ce"])]
        tok = CEF.load_tokenizer()
        for k in (1, 2, 3, 4):
            sub = new.filter(pl.col("fold") == k).select(K)
            x = CEF.attach_text(sub, "train", frames)
            model = CEF.load_model(CE / f"model_fold{k}")
            sc, inf = CEF.score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag=f"fold{k} new")
            parts.append(sub.with_columns(ce=pl.Series(sc)))
            r.nums[f"f{k}_scored"] = sub.height
            r.nums[f"f{k}_pairs_per_s"] = inf["pairs_per_s"]
            CEF.free_model(model)
            del x, sub
            gc.collect()
        train = pl.concat(parts)
        assert train.height == tr.height
        val = pl.read_parquet(CE / "ce_val.parquet", columns=K + ["ce"])
        test = pl.concat([pl.read_parquet(CE / f"ce_test_{c}.parquet", columns=K + ["ce"])
                          for c in ("US", "India", "France")])
        allx = pl.concat([train.with_columns(part=pl.lit("train")), val.with_columns(part=pl.lit("val")),
                          test.with_columns(part=pl.lit("test"))])
        assert allx.select(K).unique().height == allx.height, "duplicate (s1_id, rec_id) across parts"
        assert allx["ce"].null_count() == 0 and int(allx["ce"].is_nan().sum()) == 0
        out = allx.with_columns(ce=pl.col("ce").cast(pl.Float32)).with_columns(
            ce_gap_q=(pl.col("ce").max().over("s1_id") - pl.col("ce")).cast(pl.Float32)).select(K + ["ce", "ce_gap_q"])
        out.write_parquet(CE / "ce_extra_full.parquet")
        r.nums.update(rows=out.height, val_rows=val.height, test_rows=test.height)
        r.outs.append("data_cache/ce/ce_extra_full.parquet")


if __name__ == "__main__":
    main()
