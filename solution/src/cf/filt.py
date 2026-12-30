"""cf step A: the cheap filter.  LightGBM on the t01 kept pairs with ONLY pre-cross-encoder features: the 72 v1.1
pair / blocking-context features, the pruner's pp and rk_pp, and query-level context over the kept set (number of
kept pairs, pp max / gap / ratio, gaps to the query max of bs, cos_name, x_name_tset, addr_jacc, addr_tset).
No ce / ce2 / cexl / gap-of-ce feature, no stage-1 p.
Training rows = t01 training kept pairs (folds 1-4, data_cache/t01/op_t01full/train_rows_<U>), label y:
full model (early stop on 5% held-out training queries) + 4 fold models at the full model's best iteration ->
OOF filter scores for training rows; full-model scores for val (data_cache/v1/p/rows_<U> fold 0 at keep 0.01/cap 10)
and test (data_cache/t01/cf/test_rows_<C>.parquet).

  python -m src.cf.filt train          -> data_cache/t01/cf/filt_{full,fold1-4}.txt, fs_train/fs_val.parquet
  python -m src.cf.filt test           -> data_cache/t01/cf/fs_test_<C>.parquet
"""
from __future__ import annotations

from src.cf import common as CC  # noqa: I001

import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

K = CC.K
GAPS = ["bs", "cos_name", "x_name_tset", "addr_jacc", "addr_tset", "x_name_ratio", "m_tfidf_name_addr"]
PARAMS = dict(objective="binary", learning_rate=0.15, num_leaves=255, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=CC.C.N_THREADS,
              max_bin=255)
MAX_ROUNDS = 900


def base_cols() -> list[str]:
    return CC.cheap_feats() + ["pp", "rk_pp"]


def add_ctx(df: pl.DataFrame) -> pl.DataFrame:
    q = pl.col("s1_id")
    return df.with_columns(
        f_nkept=pl.len().over(q).cast(pl.Float32),
        f_pp_max=pl.col("pp").max().over(q).cast(pl.Float32),
        f_pp_gap=(pl.col("pp").max().over(q) - pl.col("pp")).cast(pl.Float32),
        f_pp_ratio=(pl.col("pp") / pl.col("pp").max().over(q)).cast(pl.Float32),
        f_pp_sum=pl.col("pp").sum().over(q).cast(pl.Float32),
        **{f"f_gap_{c}": (pl.col(c).max().over(q) - pl.col(c)).cast(pl.Float32) for c in GAPS})


def feats() -> list[str]:
    return base_cols() + ["f_nkept", "f_pp_max", "f_pp_gap", "f_pp_ratio", "f_pp_sum"] + [f"f_gap_{c}" for c in GAPS]


def load_train() -> pl.DataFrame:
    cols = list(dict.fromkeys([*K, "fold", "y"] + base_cols()))
    out = [pl.read_parquet(CC.DR / f"train_rows_{U}.parquet", columns=cols).with_columns(universe=pl.lit(U))
           for U in CC.UNIVERSES]
    return add_ctx(pl.concat(out, how="vertical_relaxed"))


def load_val() -> pl.DataFrame:
    import src.v1.pruner as PR
    cols = list(dict.fromkeys([*K, "fold", "y"] + base_cols()))
    out = [pl.scan_parquet(CC.P / f"rows_{U}.parquet").filter((pl.col("fold") == 0) & PR.keep_expr(0.01, 10))
           .select(cols).collect().with_columns(universe=pl.lit(U)) for U in CC.UNIVERSES]
    return add_ctx(pl.concat(out, how="vertical_relaxed"))


def load_test(ctry: str) -> pl.DataFrame:
    return add_ctx(pl.read_parquet(CC.CF / f"test_rows_{ctry}.parquet", columns=[*K] + base_cols()))


def to_x(df: pl.DataFrame, fs: list[str]) -> np.ndarray:
    import src.baseline_v1 as V
    return V.to_matrix(df, fs)


def stage_train():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    fs = feats()
    with CC.Step(f"filter train: {len(fs)} cheap features, full model + 4 fold models (OOF)"):
        tr = load_train()
        X = to_x(tr, fs)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        CC.say(f"train X {X.shape}, pos {y.mean():.4f}")
        full = lgb.Dataset(X, y, feature_name=fs, free_raw_data=False, params=PARAMS).construct()
        t0 = time.time()
        m = lgb.train(PARAMS, full.subset(np.flatnonzero(~ho).astype(np.int32)), MAX_ROUNDS,
                      valid_sets=[full.subset(np.flatnonzero(ho).astype(np.int32))],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
        best = m.best_iteration or MAX_ROUNDS
        m.save_model(str(CC.CF / "filt_full.txt"), num_iteration=best)
        m = lgb.Booster(model_file=str(CC.CF / "filt_full.txt"))
        info = dict(rows=int(X.shape[0]), best_iter=int(best), full_s=round(time.time() - t0), feats=fs)
        CC.say(f"full model best {best} in {time.time() - t0:.0f}s")
        p = np.full(X.shape[0], np.nan, np.float32)
        for k in (1, 2, 3, 4):
            t0 = time.time()
            mk = lgb.train(PARAMS, full.subset(np.flatnonzero(fold != k).astype(np.int32)), best)
            mk.save_model(str(CC.CF / f"filt_fold{k}.txt"))
            te = fold == k
            p[te] = mk.predict(X[te], num_threads=CC.C.N_THREADS)
            info[f"oof_auc_f{k}"] = float(roc_auc_score(y[te], p[te]))
            CC.say(f"fold {k}: {time.time() - t0:.0f}s auc {info[f'oof_auc_f{k}']:.5f}")
            del mk
            gc.collect()
        assert not np.isnan(p).any()
        info["oof_auc"] = float(roc_auc_score(y, p))
        tr.select(*K, "y", "fold", "universe", "pp").with_columns(fs=pl.Series(p)).write_parquet(CC.CF / "fs_train.parquet")
        del full, X, tr
        gc.collect()
        va = load_val()
        pv = m.predict(to_x(va, fs), num_threads=CC.C.N_THREADS)
        info["val_auc"] = float(roc_auc_score(va["y"].to_numpy(), pv))
        info["val_rows"] = va.height
        va.select(*K, "y", "universe", "pp").with_columns(fs=pl.Series(pv)).write_parquet(CC.CF / "fs_val.parquet")
        imp = pl.DataFrame({"feature": fs, "gain": m.feature_importance("gain")}).sort("gain", descending=True)
        info["top_features"] = imp.head(15).rows()
        CC.res_set(["filter", "train"], info)
        CC.log(f"filter train: best_iter {best}, oof auc {info['oof_auc']:.5f}, val auc {info['val_auc']:.5f}, "
               f"val rows {va.height:,}")


def stage_test():
    import lightgbm as lgb
    fs = feats()
    m = lgb.Booster(model_file=str(CC.CF / "filt_full.txt"))
    for ctry in ("US", "India"):
        with CC.Step(f"filter test {ctry}"):
            te = load_test(ctry)
            pt = m.predict(to_x(te, fs), num_threads=CC.C.N_THREADS)
            te.select(*K, "pp").with_columns(fs=pl.Series(pt)).write_parquet(CC.CF / f"fs_test_{ctry}.parquet")
            CC.res_set(["filter", f"test_{ctry}"], dict(rows=te.height, s1=te["s1_id"].n_unique()))
            del te
            gc.collect()


if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        {"train": stage_train, "test": stage_test}[st]()
