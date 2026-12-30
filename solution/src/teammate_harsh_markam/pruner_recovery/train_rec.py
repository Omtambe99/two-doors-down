"""R1 step 3: LightGBM recovery model on TRAIN extras (folds 1-4 labels only), predict val (fold 0) extras.

  --variant ce     : folds 1-2 extras, CE feature `ce` = out-of-fold MiniLM logit (model_fold1 on fold 1, model_fold2 on
                     fold 2); val prediction = mean of the predictions with ce := ce1 and ce := ce2 (both OOF for fold 0).
  --variant noce   : folds 1-4 extras, no CE feature.      --variant noce12 : folds 1-2, no CE (control for `ce`)
  --variant cev    : `ce` + the 3 CE views (swap, name, addr) of the same fold model.
  --cv 5           : 5 models, each early-stopped on a different 20% of the training S1s (hash), predictions averaged.
Early stopping only ever on TRAINING S1s, never fold 0.  -> rp_val_<variant>[_cv].parquet (s1_id, rec_id, y, pp, rp)
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import argparse
import os
os.environ.setdefault("POLARS_MAX_THREADS", "8")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score  # noqa: E402

R1 = _TM_ROOT + "/recovery/B1/"  # B1: copy of R1 train_rec.py, only this path changed
K = ["s1_id", "rec_id"]
VIEWS = ["swap", "name", "addr"]
DROP = set(K) | {"fold", "y", "universe", "country", "sub", "t", "ce", "ce1", "ce2"} | set(VIEWS) \
    | {f"{v}{k}" for v in VIEWS for k in (1, 2)}
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8, seed=0)


def load(which):
    x = pl.read_parquet(R1 + f"extras_{which}.parquet").with_columns(is_in=(pl.col("country") == "India").cast(pl.Int8))
    f = pl.read_parquet(R1 + f"feats_{which}.parquet")
    return x.join(f, on=K, how="left")


def data(variant):
    tr, va = load("tr"), load("val")
    ce_cols = []
    if variant in ("ce", "cev"):
        tr = tr.filter(pl.col("fold").is_in([1, 2])).join(pl.read_parquet(R1 + "ce_tr.parquet"), on=K, how="inner")
        va = va.join(pl.read_parquet(R1 + "ce_val.parquet"), on=K, how="left")
        ce_cols = ["ce"]
    if variant == "cev":
        tr = tr.join(pl.read_parquet(R1 + "cev_tr.parquet"), on=K, how="inner")
        va = va.join(pl.read_parquet(R1 + "cev_val.parquet"), on=K, how="left")
        ce_cols += VIEWS
    if variant == "noce12":
        tr = tr.filter(pl.col("fold").is_in([1, 2]))
    feats = [c for c in tr.columns if c not in DROP] + ce_cols
    return tr, va, feats, ce_cols


def val_matrices(va, feats, ce_cols):
    """one matrix per fold CE model (ce := ce<k>, view := view<k>); a single matrix without CE."""
    if not ce_cols:
        return [va.select(feats).to_numpy().astype(np.float32)]
    out = []
    for k in (1, 2):
        ren = {"ce": pl.col(f"ce{k}")} | {v: pl.col(f"{v}{k}") for v in ce_cols if v != "ce"}
        out.append(va.with_columns(**ren).select(feats).to_numpy().astype(np.float32))
    return out


def main(variant, cv):
    tr, va, feats, ce_cols = data(variant)
    for c in ce_cols:
        assert va[c + "1"].null_count() == 0 and tr[c].null_count() == 0
    print(len(feats), "features:", feats, flush=True)
    X = tr.select(feats).to_numpy().astype(np.float32)
    y = tr["y"].to_numpy()
    h = (tr["s1_id"].hash(7) % 10).to_numpy()
    splits = [h == 0] if cv == 1 else [(h // 2) == i for i in range(5)]
    Xvs = val_matrices(va, feats, ce_cols)
    yv = va["y"].to_numpy()
    rp = np.zeros(va.height)
    oof = np.full(len(y), np.nan)
    for i, hold in enumerate(splits):
        dtr = lgb.Dataset(X[~hold], y[~hold], feature_name=feats, free_raw_data=False)
        dho = lgb.Dataset(X[hold], y[hold], reference=dtr)
        m = lgb.train(PARAMS | dict(seed=i), dtr, 4000, valid_sets=[dho],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[hold] = m.predict(X[hold], num_iteration=m.best_iteration)
        print(f"model {i}: best_iter {m.best_iteration}  hold AUC {roc_auc_score(y[hold], oof[hold]):.5f} "
              f"AP {average_precision_score(y[hold], oof[hold]):.4f}", flush=True)
        m.save_model(R1 + f"rec_{variant}{'_cv' if cv > 1 else ''}_{i}.txt", num_iteration=m.best_iteration)
        rp += np.mean([m.predict(Xv, num_iteration=m.best_iteration) for Xv in Xvs], axis=0) / len(splits)
        if i == 0:
            imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda t: -t[1])[:15]
            print("top gain:", [(f, round(g)) for f, g in imp], flush=True)
    s = ~np.isnan(oof)
    print(f"TRAIN held-out (S1-level, never fold 0): AUC {roc_auc_score(y[s], oof[s]):.5f} AP {average_precision_score(y[s], oof[s]):.4f} "
          f"logloss {log_loss(y[s], oof[s]):.5f}", flush=True)
    print(f"VAL extras AUC {roc_auc_score(yv, rp):.5f} AP {average_precision_score(yv, rp):.4f} logloss {log_loss(yv, rp):.5f} "
          f"| mean pred {rp.mean():.5f} vs rate {yv.mean():.5f}", flush=True)
    for th in (0.5, 0.7, 0.75, 0.8, 0.9):
        q = rp >= th
        print(f"  rp>={th}: {q.sum():,} pairs, {yv[q].sum():,} true ({yv[q].mean() if q.sum() else 0:.3f})", flush=True)
    va.select(K + ["y", "pp", "country"]).with_columns(rp=pl.Series(rp)).write_parquet(
        R1 + f"rp_val_{variant}{'_cv' if cv > 1 else ''}.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="ce")
    ap.add_argument("--cv", type=int, default=1)
    a = ap.parse_args()
    main(a.variant, a.cv)
