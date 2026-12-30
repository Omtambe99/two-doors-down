"""Candidate-recall proxy test, step 2: ce2 (MiniLM cross-encoder v2, data_cache/ce2) scores for the t01 extra pairs.

  python -m src.v1.t01_ce val     # val extras (data_cache/t01/extra_pairs_val.parquet) with model_full
                                  # -> data_cache/t01/ce2_extra_val.parquet (s1_id, rec_id, ce)
  python -m src.v1.t01_ce train   # training extras (extra_pairs_train.parquet): fold k with model_fold{k} (OOF, as the
                                  # t03 rows of data_cache/ce2/oof_fold{k}.parquet) -> ce2_extra_train.parquet
  python -m src.v1.t01_ce build   # data_cache/ce2/ce_extra_full.parquet (t03 train OOF + val + test) + the new scores
                                  # -> data_cache/t01/ce_extra_t01.parquet (s1_id, rec_id, ce, ce_gap_q) with ce_gap_q
                                  # recomputed over the t01 kept set (test rows unchanged: no test extras are scored)

Text = raw business_name | business_address (src/v1/ce_features.text_frames, unchanged); scorer = the low-memory
synchronous src/france/v3_ce.predict_packed_lowmem (via score_main_thread); tokenizer / max_len / batch as ce2.
Protocol: the fold models never saw fold k; model_full never saw fold 0.  Nothing is trained.  Threads: CE_THREADS.
Log: eda_outputs/13_recall_t01.log (ce_features.Run redirected).
"""
from __future__ import annotations

import os

os.environ.setdefault("CE_THREADS", "4")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from src.v1 import ce_features as CEF  # noqa: E402,I001  (thread / HF env first)
from src.france import v3_ce as V3  # noqa: E402  (predict_packed_lowmem / score_main_thread; re-points CEF.LOG)

import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = CEF.ROOT
CACHE = CEF.CACHE
CE2 = CACHE / "ce2"
T01 = CACHE / "t01"
CEF.LOG = ROOT / "eda_outputs" / "13_recall_t01.log"
CEF.RES = T01 / "ce_results.json"
K = ["s1_id", "rec_id"]


def _score(model, tok, pairs: pl.DataFrame, tag: str) -> np.ndarray:
    x = CEF.attach_text(pairs.select(*K), "train")
    sc, inf = V3.score_main_thread(model, tok, x["a"].to_list(), x["b"].to_list(), tag=tag)
    del x
    gc.collect()
    return sc, inf


def stage_val():
    from sklearn.metrics import roc_auc_score
    out = T01 / "ce2_extra_val.parquet"
    with CEF.Run("python -m src.v1.t01_ce val: ce2 model_full on the val (fold 0) t01 extra pairs -> "
                 "data_cache/t01/ce2_extra_val.parquet") as r:
        if out.exists():
            CEF.say(f"{out} exists: kept")
            return
        ex = pl.read_parquet(T01 / "extra_pairs_val.parquet")
        model, tok = CEF.load_model(CE2 / "model_full"), CEF.load_tokenizer()
        sc, inf = _score(model, tok, ex, "val extras")
        o = ex.select(*K, "y").with_columns(ce=pl.Series(sc, dtype=pl.Float32))
        assert o["ce"].null_count() == 0 and int(o["ce"].is_nan().sum()) == 0
        o.select(*K, "ce").write_parquet(out)
        y = o["y"].to_numpy()
        r.nums.update(pairs=o.height, pos=int(y.sum()), pairs_per_s=inf["pairs_per_s"],
                      auc=float(roc_auc_score(y, sc)), mean_ce_pos=float(sc[y == 1].mean()),
                      mean_ce_neg=float(sc[y == 0].mean()))
        r.outs.append("data_cache/t01/ce2_extra_val.parquet")
        CEF.res_set(["val"], dict(r.nums))
        CEF.free_model(model)


def stage_train():
    from sklearn.metrics import roc_auc_score
    out = T01 / "ce2_extra_train.parquet"
    with CEF.Run("python -m src.v1.t01_ce train: ce2 model_fold{k} on the fold-k t01 extra training pairs (OOF) -> "
                 "data_cache/t01/ce2_extra_train.parquet") as r:
        if out.exists():
            CEF.say(f"{out} exists: kept")
            return
        ex = pl.read_parquet(T01 / "extra_pairs_train.parquet")
        assert ex.select(K).unique().height == ex.height and set(ex["fold"].unique().to_list()) == {1, 2, 3, 4}
        frames = CEF.text_frames("train")
        parts = []
        for k in (1, 2, 3, 4):
            pk = T01 / f"ce2_extra_train_fold{k}.parquet"
            sub = ex.filter(pl.col("fold") == k)
            if pk.exists():
                CEF.say(f"fold {k}: done already")
                parts.append(pl.read_parquet(pk))
                continue
            model, tok = CEF.load_model(CE2 / f"model_fold{k}"), CEF.load_tokenizer()
            x = CEF.attach_text(sub.select(*K), "train", frames)
            sc, inf = V3.score_main_thread(model, tok, x["a"].to_list(), x["b"].to_list(), tag=f"fold{k} extras")
            del x
            o = sub.select(*K, "y", "fold").with_columns(ce=pl.Series(sc, dtype=pl.Float32))
            assert o["ce"].null_count() == 0 and int(o["ce"].is_nan().sum()) == 0
            o.write_parquet(pk)
            parts.append(o)
            y = sub["y"].to_numpy()
            r.nums.update({f"f{k}_pairs": o.height, f"f{k}_auc": float(roc_auc_score(y, sc)),
                           f"f{k}_pairs_per_s": inf["pairs_per_s"]})
            CEF.say(f"fold {k}: {o.height:,} extras, OOF auc {r.nums[f'f{k}_auc']:.5f}")
            CEF.free_model(model)
            gc.collect()
        o = pl.concat(parts)
        assert o.height == ex.height
        o.select(*K, "ce").write_parquet(out)
        y = o["y"].to_numpy()
        r.nums.update(pairs=o.height, pos=int(y.sum()), auc_all=float(roc_auc_score(y, o["ce"].to_numpy())))
        r.outs.append("data_cache/t01/ce2_extra_train.parquet")
        CEF.res_set(["train"], dict(r.nums))


def stage_build():
    out = T01 / "ce_extra_t01.parquet"
    with CEF.Run("python -m src.v1.t01_ce build: ce_extra_full (t03 train OOF + val + test) + t01 extras -> "
                 "data_cache/t01/ce_extra_t01.parquet, ce_gap_q recomputed over the t01 kept set") as r:
        old = pl.read_parquet(CE2 / "ce_extra_full.parquet")
        new = pl.concat([pl.read_parquet(T01 / "ce2_extra_train.parquet"), pl.read_parquet(T01 / "ce2_extra_val.parquet")])
        assert new.join(old.select(K), on=K, how="semi").height == 0, "an extra pair is already in ce_extra_full"
        allx = pl.concat([old.select(*K, "ce"), new.select(*K, pl.col("ce").cast(pl.Float32))])
        assert allx.select(K).unique().height == allx.height
        assert allx["ce"].null_count() == 0 and int(allx["ce"].is_nan().sum()) == 0
        o = allx.with_columns(ce_gap_q=(pl.col("ce").max().over("s1_id") - pl.col("ce")).cast(pl.Float32)).select(
            *K, "ce", "ce_gap_q")
        o.write_parquet(out)
        # checks: queries without extras keep their old ce_gap_q exactly (test + untouched train/val queries);
        # queries with extras: the gap can only grow or stay for old rows (the max over a superset)
        touched = new.select("s1_id").unique()
        j = old.join(o, on=K, how="inner", suffix="_new")
        assert j.height == old.height
        jt = j.join(touched, on="s1_id", how="semi")
        ju = j.join(touched, on="s1_id", how="anti")
        r.nums.update(rows=o.height, rows_old=old.height, rows_new=new.height, queries_with_extras=touched.height,
                      untouched_rows=ju.height,
                      untouched_gap_maxabs=float((ju["ce_gap_q"] - ju["ce_gap_q_new"]).abs().max()),
                      untouched_ce_maxabs=float((ju["ce"] - ju["ce_new"]).abs().max()),
                      touched_rows=jt.height, touched_gap_min_delta=float((jt["ce_gap_q_new"] - jt["ce_gap_q"]).min()),
                      touched_rows_gap_changed=int(((jt["ce_gap_q_new"] - jt["ce_gap_q"]).abs() > 0).sum()),
                      extra_is_query_max=int((o.join(new.select(K), on=K, how="semi")["ce_gap_q"] == 0).sum()))
        assert r.nums["untouched_gap_maxabs"] == 0 and r.nums["untouched_ce_maxabs"] == 0
        assert r.nums["touched_gap_min_delta"] >= -1e-6, r.nums
        r.outs.append("data_cache/t01/ce_extra_t01.parquet")
        CEF.res_set(["build"], dict(r.nums))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(CEF.N_THREADS)
    {"val": stage_val, "train": stage_train, "build": stage_build}[sys.argv[1]]()
