"""BM_A step 2b: LightGBM on reverse-blocking proposals of TRAINING S1s (folds 1-4, labels from GT), 5 bags early-stopped
on disjoint 20% slices of the training S1s (hash) - never fold 0.  Predict fold-0 proposals.
  python rb_train.py [--tag base] [--ce]   -> rbm_<tag>_<i>.txt, rbp_val_<tag>.parquet (s1_id, rec_id, universe, country, y, rbp)
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import argparse, os, json
os.environ.setdefault("POLARS_MAX_THREADS", "8")
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

D = _TM_ROOT + "/ber_stage3/data/"
O = os.environ.get("RB_OUT", _TM_ROOT + "/bmiss/BM_A/")
K = ["s1_id", "rec_id"]
META = {"s1_id", "rec_id", "y", "universe", "country", "role", "fold", "sub"}
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=12, seed=0)


def load(ce=False):
    spl = pl.read_parquet(D + "val_split_s1_ids.parquet", columns=["s1_id", "universe", "country", "role", "fold", "sub"])
    gt = pl.read_parquet(D + "train_gt_pairs.parquet", columns=K).with_columns(y=pl.lit(1, pl.Int8))
    xs = []
    for u in os.environ.get("RB_UNIS", "IN,US_A,US_B").split(","):
        x = pl.read_parquet(O + f"pf_{u}.parquet")
        xs.append(x)
    x = pl.concat(xs, how="diagonal_relaxed").join(spl, on="s1_id", how="left")
    assert x["role"].null_count() == 0
    x = x.join(gt, on=K, how="left").with_columns(pl.col("y").fill_null(0), is_in=(pl.col("country") == "India").cast(pl.Int8))
    if ce:
        c = pl.read_parquet(O + "ce_props.parquet")
        x = x.join(c, on=K, how="left")
    return x


def main(tag, ce):
    x = load(ce)
    tr = x.filter(pl.col("role") == "train")
    va = x.filter(pl.col("role") == "val")
    if ce:
        tr = tr.filter(pl.col("fold").is_in([1, 2]))
        tr = tr.with_columns(ce=pl.when(pl.col("fold") == 1).then(pl.col("ce1")).otherwise(pl.col("ce2")))
    feats = [c for c in x.columns if c not in META and c not in ("ce1", "ce2") and x[c].dtype != pl.String]
    if ce:
        feats = feats + ["ce"]
    print(len(feats), "features:", feats, flush=True)
    print(f"train {tr.height:,} pairs ({tr['y'].sum():,} true), val {va.height:,} ({va['y'].sum():,} true)", flush=True)
    X = tr.select(feats).to_numpy().astype(np.float32)
    y = tr["y"].to_numpy()
    h = (tr["s1_id"].hash(7) % 10).to_numpy()
    splits = [(h // 2) == i for i in range(5)]
    if ce:
        Xvs = [va.with_columns(ce=pl.col(f"ce{k}")).select(feats).to_numpy().astype(np.float32) for k in (1, 2)]
    else:
        Xvs = [va.select(feats).to_numpy().astype(np.float32)]
    rp = np.zeros(va.height)
    oof = np.full(len(y), np.nan)
    for i, hold in enumerate(splits):
        dtr = lgb.Dataset(X[~hold], y[~hold], feature_name=feats, free_raw_data=False)
        dho = lgb.Dataset(X[hold], y[hold], reference=dtr)
        m = lgb.train(PARAMS | dict(seed=i), dtr, 4000, valid_sets=[dho], callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[hold] = m.predict(X[hold], num_iteration=m.best_iteration)
        print(f"model {i}: best_iter {m.best_iteration} hold AUC {roc_auc_score(y[hold], oof[hold]):.5f} "
              f"AP {average_precision_score(y[hold], oof[hold]):.4f}", flush=True)
        m.save_model(O + f"rbm_{tag}_{i}.txt", num_iteration=m.best_iteration)
        rp += np.mean([m.predict(Xv, num_iteration=m.best_iteration) for Xv in Xvs], axis=0) / 5
        if i == 0:
            imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda t: -t[1])[:20]
            print("top gain:", [(f, round(g)) for f, g in imp], flush=True)
    json.dump(feats, open(O + f"rbm_{tag}_feats.json", "w"))
    yv = va["y"].to_numpy()
    print(f"TRAIN oof AUC {roc_auc_score(y, oof):.5f} AP {average_precision_score(y, oof):.4f} | VAL AUC {roc_auc_score(yv, rp):.5f} "
          f"AP {average_precision_score(yv, rp):.4f} mean pred {rp.mean():.5f} rate {yv.mean():.5f}", flush=True)
    for c in ("US", "India"):
        mv = (va["country"] == c).to_numpy()
        mt = (tr["country"] == c).to_numpy()
        for th in (0.3, 0.5, 0.7, 0.8, 0.9):
            q = mv & (rp >= th)
            qt = mt & (oof >= th)
            print(f"  {c} rbp>={th}: val {q.sum():,} pairs {yv[q].sum():,} true ({yv[q].mean() if q.sum() else 0:.3f}) | "
                  f"train-oof prec {y[qt].mean() if qt.sum() else 0:.3f}", flush=True)
    va.select(K + ["universe", "country", "y"]).with_columns(rbp=pl.Series(rp)).write_parquet(O + f"rbp_val_{tag}.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--ce", action="store_true")
    a = ap.parse_args()
    main(a.tag, a.ce)
