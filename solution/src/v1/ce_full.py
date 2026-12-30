"""Cross-encoder v2: the ce_features recipe retrained on the kept pairs of ALL 1.76M training queries (t03full:
data_cache/v1/p/op_t03full/train_rows_<U>.parquet, 8.07M pairs) instead of v1's 400K queries (1.83M pairs).

  python -m src.v1.ce_full folds     # 4 fold models (model k on folds != k) -> OOF ce of fold k (per-fold parquet)
  python -m src.v1.ce_full full      # full model on folds 1-4 -> ce of val fold 0 + test (same kept pairs as t03)
  python -m src.v1.ce_full extra     # -> data_cache/ce2/ce_extra_full.parquet (s1_id, rec_id, ce, ce_gap_q) for the
                                     #    V12_EXTRA hook of src/baseline_v12full.py

Same model / tokenization / training loop as src/v1/ce_features.py (imported), outputs in data_cache/ce2/.  Resume:
a fold whose model_fold{k}/train_stats.json and oof_fold{k}.parquet exist is skipped; the full model likewise.
Nothing is trained on fold 0; no country / id input.  Log: eda_outputs/08_ce.log.
"""
from __future__ import annotations

from src.v1 import ce_features as CEF  # noqa: I001  (thread / HF env first)

import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import polars as pl  # noqa: E402

CACHE = CEF.CACHE
CE2 = CACHE / "ce2"
CE2.mkdir(parents=True, exist_ok=True)
DR = CACHE / "v1" / "p" / "op_t03full"
OP = CACHE / "v1" / "p" / "op_t03"
K = ["s1_id", "rec_id"]


def train_pairs() -> pl.DataFrame:
    return pl.concat([pl.read_parquet(DR / f"train_rows_{U}.parquet", columns=K + ["y", "fold"])
                      for U in ("US_A", "US_B", "IN")]).with_columns(pl.col("y").cast(pl.Int8),
                                                                     pl.col("fold").cast(pl.Int8))


def _model(tag: str, df: pl.DataFrame):
    d = CE2 / f"model_{tag}"
    done = d / "train_stats.json"
    if done.exists():
        CEF.say(f"{tag}: reusing saved model")
        return CEF.load_model(d), CEF.load_tokenizer(), json.loads(done.read_text(encoding="utf-8"))
    return CEF.train_model(df, tag, save_dir=d)


def stage_folds():
    from sklearn.metrics import roc_auc_score
    with CEF.Run("python -m src.v1.ce_full folds: 4 fold models on the kept pairs of ALL training queries (model k on "
                 "folds != k, 1 epoch) -> OOF ce of fold k -> data_cache/ce2/oof_fold{k}.parquet") as r:
        src = train_pairs()
        frames = CEF.text_frames("train")
        df = CEF.attach_text(src, "train", frames)
        del frames
        gc.collect()
        r.nums["pairs"] = df.height
        for k in (1, 2, 3, 4):
            out = CE2 / f"oof_fold{k}.parquet"
            if out.exists() and (CE2 / f"model_fold{k}" / "train_stats.json").exists():
                CEF.say(f"fold {k}: done already")
                continue
            model, tok, st = _model(f"fold{k}", df.filter(pl.col("fold") != k))
            sub = df.filter(pl.col("fold") == k)
            sc, inf = CEF.score_pairs(model, tok, sub["a"].to_list(), sub["b"].to_list(), tag=f"fold{k} oof")
            auc = float(roc_auc_score(sub["y"].to_numpy(), sc))
            sub.select(K).with_columns(ce=pl.Series(sc)).write_parquet(out)
            r.nums.update({f"f{k}_train_pairs": st["train_pairs"], f"f{k}_holdout_logloss": st["best"]["logloss"],
                           f"f{k}_oof_auc": auc, f"f{k}_pairs_per_s": st.get("train_pairs_per_s")})
            CEF.say(f"fold {k}: OOF auc {auc:.5f}")
            CEF.free_model(model)
            del sub
            gc.collect()
        r.outs.append("data_cache/ce2/oof_fold{1-4}.parquet")


def stage_full():
    from sklearn.metrics import roc_auc_score
    with CEF.Run("python -m src.v1.ce_full full: full model on the kept pairs of ALL training queries (folds 1-4) -> "
                 "ce of val fold 0 + test -> data_cache/ce2/ce_val.parquet, ce_test_*.parquet") as r:
        if not (CE2 / "model_full" / "train_stats.json").exists():
            df = CEF.attach_text(train_pairs(), "train")
            model, tok, st = _model("full", df)
            del df
            gc.collect()
        else:
            model, tok, st = _model("full", None)
        r.nums.update(train_pairs=st["train_pairs"], holdout_logloss=st["best"]["logloss"])
        va = pl.read_parquet(OP / "valpred.parquet", columns=K + ["y"])
        x = CEF.attach_text(va, "train")
        sc, _ = CEF.score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag="val")
        r.nums["val_auc"] = float(roc_auc_score(x["y"].to_numpy(), sc))
        va.select(K).with_columns(ce=pl.Series(sc)).write_parquet(CE2 / "ce_val.parquet")
        del x
        gc.collect()
        fr = CEF.text_frames("test")
        for c in ("US", "India", "France"):
            te = pl.read_parquet(OP / f"pred_test_{c}.parquet", columns=K)
            x = CEF.attach_text(te, "test", fr)
            sc, _ = CEF.score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag=f"test {c}")
            te.with_columns(ce=pl.Series(sc)).write_parquet(CE2 / f"ce_test_{c}.parquet")
            r.nums[f"test_{c}_rows"] = te.height
            del x
            gc.collect()
        CEF.free_model(model)
        r.outs += ["data_cache/ce2/ce_val.parquet", "data_cache/ce2/ce_test_{US,India,France}.parquet"]


def stage_extra():
    with CEF.Run("python -m src.v1.ce_full extra: OOF train ce + val + test ce -> data_cache/ce2/ce_extra_full.parquet "
                 "(ce, ce_gap_q)") as r:
        tr = pl.concat([pl.read_parquet(CE2 / f"oof_fold{k}.parquet") for k in (1, 2, 3, 4)])
        assert tr.height == train_pairs().height
        va = pl.read_parquet(CE2 / "ce_val.parquet")
        te = pl.concat([pl.read_parquet(CE2 / f"ce_test_{c}.parquet") for c in ("US", "India", "France")])
        allx = pl.concat([tr, va, te])
        assert allx.select(K).unique().height == allx.height
        assert allx["ce"].null_count() == 0 and int(allx["ce"].is_nan().sum()) == 0
        out = allx.with_columns(ce=pl.col("ce").cast(pl.Float32)).with_columns(
            ce_gap_q=(pl.col("ce").max().over("s1_id") - pl.col("ce")).cast(pl.Float32)).select(K + ["ce", "ce_gap_q"])
        out.write_parquet(CE2 / "ce_extra_full.parquet")
        r.nums.update(rows=out.height, train=tr.height, val=va.height, test=te.height)
        r.outs.append("data_cache/ce2/ce_extra_full.parquet")


if __name__ == "__main__":
    {"folds": stage_folds, "full": stage_full, "extra": stage_extra}[sys.argv[1]]()
