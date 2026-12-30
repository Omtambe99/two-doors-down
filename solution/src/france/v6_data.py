"""France v6, step 1: pseudo labels, the enlarged stage-1 row table, stage 1 (+ 4 OOF fold models) and the stage-2
training rows.

  python -m src.france.v6_data pseudo    # v5 final p + file 25's France predictions -> y_pseudo (1 / 0 / null) per
                                         # test France kept pair + its France fold -> data_cache/fr/v6/pseudo.parquet
  python -m src.france.v6_data rows      # v4's stage-1 row table (scratch train_rows_v4.parquet, read) + pseudo rows
                                         # of folds 1-4 (test_France_rows features + sub1_sim + cexl of
                                         # cexl_test_France) -> scratch train_rows_v6.parquet (tag / universe FR_test)
  python -m src.france.v6_data s1        # stage 1 = v4's recipe on the enlarged rows: v1 params, early stop on 5%
                                         # held-out training queries, 4 OOF fold models -> data_cache/fr/v6/s1/
                                         # (s1_full.txt, s1_fold{1-4}.txt, oof.parquet); resumable (s1_meta.json)
  python -m src.france.v6_data s2feat    # stage-2 features on the OOF rows with p >= P_FLOOR per universe (real train
                                         # records / synthetic FR_v2 records / real test France records)
                                         # -> s1/s2_train.parquet (+ s2_keys.parquet in the same row order)
"""
from __future__ import annotations

from src.france import v6_common as C  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.france import v2_variant as V2V  # noqa: E402
from src.france import ovh_b_test as BTst  # noqa: E402

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

C.repoint()
K = C.K
S1D = C.S1D


def _meta() -> dict:
    p = S1D / "s1_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _meta_set(**kw):
    m = _meta()
    m.update(kw)
    (S1D / "s1_meta.json").write_text(json.dumps(m, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
def stage_pseudo():
    if C.PSEUDO.exists():
        C.say("pseudo: done already")
        return
    with C.Run("[v6] pseudo labels: v5 final p (pred_test_France_v5r30) + France predictions of 25_FCXRC_FRV5: y = 1 if "
               f"p >= {C.POS_P} and in file 25, 0 if p <= {C.NEG_P}, else null; France fold from syn_FR_v2/folds "
               "(= syn_FR_b1's); B1's pseudo labels (france_cexl.parquet) for reference") as r:
        assert V2V.sha256(C.FILE25) == C.SHA25, "25's sha changed"
        p5 = pl.read_parquet(C.PRED_V5, columns=K + ["p"]).rename({"p": "p_v5"})
        f25 = V2V.france_pairs_of(C.FILE25).with_columns(in25=pl.lit(True))
        assert f25.join(p5, on=K, how="anti").height == 0, "file 25 France pairs outside the v5 score file"
        folds = C.fr_folds()
        x = (p5.join(f25, on=K, how="left", maintain_order="left").with_columns(pl.col("in25").fill_null(False))
             .join(folds, on="s1_id", how="left", maintain_order="left"))
        assert x["fold"].null_count() == 0 and x.height == p5.height
        x = x.with_columns(y_pseudo=pl.when((pl.col("p_v5") >= C.POS_P) & pl.col("in25")).then(pl.lit(1, pl.Int8))
                           .when(pl.col("p_v5") <= C.NEG_P).then(pl.lit(0, pl.Int8)).otherwise(pl.lit(None, pl.Int8)))
        C.write_atomic(x.select(*K, "fold", "p_v5", "in25", "y_pseudo"), C.PSEUDO)
        cnt = x.group_by("fold", "y_pseudo").len().sort("fold", "y_pseudo")
        out = {"pairs": x.height, "s1": x["s1_id"].n_unique(), "file25_pairs": f25.height,
               "pos": int((x["y_pseudo"] == 1).sum()), "neg": int((x["y_pseudo"] == 0).sum()),
               "uncertain": int(x["y_pseudo"].null_count()),
               "p_ge_098_not_in_25": int(((x["p_v5"] >= C.POS_P) & ~x["in25"]).sum()),
               "in25_below_098": int((x["in25"] & (x["p_v5"] < C.POS_P)).sum()),
               "by_fold": {f"fold{int(f)}": {("pos" if y == 1 else "neg" if y == 0 else "unc"): int(n)
                                              for ff, y, n in cnt.iter_rows() if ff == f}
                           for f in sorted(x["fold"].unique().to_list())},
               "train_rows_folds1_4": int(((x["fold"] >= 1) & x["y_pseudo"].is_not_null()).sum()),
               "heldout_fold0_rows": int((x["fold"] == 0).sum()),
               "heldout_fold0_s1": int(x.filter(pl.col("fold") == 0)["s1_id"].n_unique())}
        # reference: B1's pseudo labels used by the cloud cross-encoders
        b1 = pl.read_parquet(C.CACHE / "cexl" / "france_cexl.parquet", columns=["source", *K, "y_pseudo"]).filter(
            pl.col("source") == "test_France").rename({"y_pseudo": "y_b1"})
        j = x.join(b1, on=K, how="left")
        both = j.filter(pl.col("y_pseudo").is_not_null() & pl.col("y_b1").is_not_null())
        out["vs_B1_pseudo"] = {"b1_pos": int((j["y_b1"] == 1).sum()), "b1_neg": int((j["y_b1"] == 0).sum()),
                               "both_labelled": both.height,
                               "agree": round(float((both["y_pseudo"] == both["y_b1"]).mean()), 5),
                               "v5_labelled_b1_not": int((j["y_pseudo"].is_not_null() & j["y_b1"].is_null()).sum()),
                               "b1_labelled_v5_not": int((j["y_pseudo"].is_null() & j["y_b1"].is_not_null()).sum())}
        C.res_set(["pseudo"], out)
        r.nums.update({k: v for k, v in out.items() if not isinstance(v, dict)})
        r.nums["vs_B1_agree"] = out["vs_B1_pseudo"]["agree"]
        r.outs.append(C.rel(C.PSEUDO))
        print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
def stage_rows():
    if C.TR_ROWS_V6.exists():
        C.say("rows: done already")
        return
    L2, L3, cols = C.C4.feats()
    base = [c for c in cols if c != C.FEAT]
    with C.Run("[v6] stage-1 row table: v4's rows (real t03full folds 1-4 + synthetic FR_v2 folds 1-4, scratch "
               "train_rows_v4.parquet) + pseudo-labelled test France rows of folds 1-4 (test_France_rows features + "
               "sub1_sim + cexl / cexl_gap_q of cexl_test_France) -> scratch train_rows_v6.parquet") as r:
        v4 = pl.read_parquet(C.TR_ROWS_V4)
        n_oof4 = pl.scan_parquet(C.M4 / "oof.parquet").select(pl.len()).collect().item()
        assert v4.height == n_oof4, (v4.height, n_oof4)
        assert set(base + C.CX_FEATS + [C.FEAT, "y", "fold", "tag", "universe"]) <= set(v4.columns)
        r.nums.update(v4_rows=v4.height, v4_cols=len(v4.columns))
        ps = pl.read_parquet(C.PSEUDO).filter(pl.col("y_pseudo").is_not_null() & (pl.col("fold") >= 1))
        rows = pl.read_parquet(BTst.ROWS, columns=K + base)
        x = ps.select(*K, y=pl.col("y_pseudo").cast(pl.Int8), fold=pl.col("fold").cast(pl.Int16)).join(
            rows, on=K, how="left", maintain_order="left")
        del rows
        assert x.height == ps.height and x["x_name_ratio"].null_count() == 0, "pseudo rows without features"
        x = C.C4.attach_cx(VF.attach(x, "test"), C.C4.cx_table("test_France"))
        x = x.with_columns(tag=pl.lit(C.FR_TEST), universe=pl.lit(C.FR_TEST)).select(v4.columns)
        r.nums.update(pseudo_rows=x.height, pseudo_queries=x["s1_id"].n_unique(), pseudo_pos_rate=float(x["y"].mean()),
                      pseudo_sub1_share=float((x[C.FEAT] >= 0).mean()))
        from sklearn.metrics import roc_auc_score
        r.nums["pseudo_cexl_auc"] = float(roc_auc_score(x["y"].to_numpy(), x["cexl"].to_numpy()))
        for k in (1, 2, 3, 4):
            r.nums[f"pseudo_rows_f{k}"] = int((x["fold"] == k).sum())
        tr = pl.concat([v4, x], how="vertical_relaxed")
        del v4, x
        gc.collect()
        C.write_atomic(tr, C.TR_ROWS_V6)
        r.nums.update(rows=tr.height, queries=tr["s1_id"].n_unique())
        r.outs.append(str(C.TR_ROWS_V6))
        del tr
        gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
def stage_s1():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    import src.baseline_v1 as V
    L2, L3, cols = C.C4.feats()
    meta = _meta()
    fp = {"tags": ["FR_v2", C.FR_TEST], "L2": L2, "L3": L3, "seed": 0, "real": "t03full", "cx": C.CX_FEATS,
          "pseudo": "v5 p>=0.98&in25 / p<=0.02, France folds 1-4"}
    if meta.get("fp") != fp:
        meta = {"fp": fp}
        (S1D / "s1_meta.json").write_text(json.dumps(meta, indent=1))
    if meta.get("oof_done") and (S1D / "oof.parquet").exists():
        C.say("s1: done already")
        return
    params = dict(V.lgb_params(), num_threads=C.N_THREADS)
    with C.Run(f"[v6] stage-1 (v4 recipe, {len(L2)} features) on REAL t03full rows + SYNTHETIC FR_v2 folds 1-4 + "
               f"PSEUDO-LABELLED test France folds 1-4: early stop on 5% held-out training queries + 4 OOF fold models "
               f"({C.N_THREADS} threads)") as r:
        tr = pl.read_parquet(C.TR_ROWS_V6, columns=list(dict.fromkeys(K + ["y", "fold", "tag", "universe"] + L2)))
        X = V.to_matrix(tr, L2)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        keys = tr.select(*K, "y", "fold", "tag", "universe")
        tagv = keys["tag"].to_numpy()
        r.nums.update(rows=X.shape[0], queries=tr["s1_id"].n_unique(), pos=int(y.sum()), pos_rate=float(y.mean()),
                      n_feats=len(L2), threads=C.N_THREADS, X_gb=round(X.nbytes / 1e9, 2),
                      **{f"rows_{t}": int((tagv == t).sum()) for t in np.unique(tagv)})
        del tr, hold
        gc.collect()
        full = lgb.Dataset(X, y, feature_name=L2, free_raw_data=False, params=params).construct()
        if meta.get("best_iter") and (S1D / "s1_full.txt").exists():
            m = lgb.Booster(model_file=str(S1D / "s1_full.txt"))
            best = meta["best_iter"]
            C.say(f"full model loaded (best_iter {best})")
        else:
            t1 = time.time()
            m = lgb.train(params, full.subset(np.flatnonzero(~ho).astype(np.int32)), 4000,
                          valid_sets=[full.subset(np.flatnonzero(ho).astype(np.int32))],
                          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            best = m.best_iteration or 4000
            m.save_model(str(S1D / "s1_full.txt"), num_iteration=best)
            _meta_set(best_iter=best, train_s=round(time.time() - t1),
                      holdout_logloss=float(m.best_score["valid_0"]["binary_logloss"]))
            m = lgb.Booster(model_file=str(S1D / "s1_full.txt"))
            C.say(f"full model: best_iter {best}, {time.time() - t1:.0f}s")
        meta = _meta()
        r.nums.update(best_iter=best, train_s=meta.get("train_s"), holdout_logloss=meta.get("holdout_logloss"))
        imp = pl.DataFrame({"feature": L2, "gain": m.feature_importance("gain")}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        imp.write_csv(S1D / "importance_s1.csv")
        names = imp["feature"].to_list()
        for f in [C.FEAT] + C.CX_FEATS:
            r.nums[f"{f}_gain_share"] = float(imp.filter(pl.col("feature") == f)["share"][0])
            r.nums[f"{f}_gain_rank"] = names.index(f) + 1
        p = np.full(X.shape[0], np.nan, np.float32)
        for k in (1, 2, 3, 4):
            fk = S1D / f"s1_fold{k}.txt"
            t1 = time.time()
            if meta.get(f"fold{k}_done") and fk.exists():
                mk = lgb.Booster(model_file=str(fk))
            else:
                mk = lgb.train(params, full.subset(np.flatnonzero(fold != k).astype(np.int32)), best)
                mk.save_model(str(fk))
                _meta_set(**{f"fold{k}_done": True, f"fold{k}_s": round(time.time() - t1)})
            te = fold == k
            p[te] = V.predict_np(mk, X[te])
            r.nums[f"oof_auc_f{k}"] = float(roc_auc_score(y[te], p[te]))
            C.say(f"fold {k}: {time.time() - t1:.0f}s auc {r.nums[f'oof_auc_f{k}']:.5f}")
            del mk
            gc.collect()
        assert not np.isnan(p).any()
        for tg in np.unique(tagv):
            sel = tagv == tg
            r.nums[f"oof_auc_{tg}"] = float(roc_auc_score(y[sel], p[sel]))
        C.write_atomic(keys.with_columns(p=pl.Series(p)), S1D / "oof.parquet")
        _meta_set(oof_done=True)
        r.outs += [C.rel(S1D / "s1_full.txt"), C.rel(S1D) + "/s1_fold{1-4}.txt", C.rel(S1D / "oof.parquet")]
        C.res_set(["s1"], dict(r.nums))
        del full, X, y, p, keys
        gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
def stage_s2feat():
    import src.baseline_v1 as V
    from src.v1 import stage2 as S2
    if (S1D / "s2_train.parquet").exists() and (S1D / "s2_keys.parquet").exists():
        C.say("s2feat: done already")
        return
    L2, L3, cols = C.C4.feats()
    with C.Run("[v6] stage-2 features on the OOF stage-1 scores (p >= P_FLOOR; per real universe / FR_v2 / FR_test; "
               "real train records / synthetic records / real test France records) -> s2_train + s2_keys") as r:
        oof = pl.read_parquet(S1D / "oof.parquet")
        s2p, keys_out = [], []
        for U in C.TRAIN_U:
            k = oof.filter((pl.col("universe") == U) & (pl.col("p") >= V.P_FLOOR)).select(*K, "y", "fold", "tag", "p")
            tu = pl.scan_parquet(C.TR_ROWS_V6).filter(pl.col("universe") == U).select(K + cols + C.CX_FEATS).collect()
            x = k.join(tu, on=K, how="left")
            del tu
            assert x.height == k.height and x["cexl"].null_count() == 0
            if U in C.REAL_U:
                recs = V.load_recs("train", x["rec_id"])
            elif U == "FR_v2":
                recs = C.SP.load_syn_recs(U, x["rec_id"])
            else:
                recs = BTst.france_recs().join(x["rec_id"].unique().to_frame("rec_id"), on="rec_id", how="semi")
            f = S2.s2_features(V.s2_input(x), recs)
            for c in [C.FEAT] + C.CX_FEATS:
                assert c in f.columns, c
            s2p.append(f.select(list(dict.fromkeys(["s1_id", "y", "tag"] + L3))))
            keys_out.append(f.select(*K, "y", universe=pl.lit(U), p=pl.col("p").cast(pl.Float64)))
            r.nums[f"{U}_s2_rows"] = f.height
            r.nums[f"{U}_s2_pos_rate"] = float(f["y"].mean())
            C.say(f"s2 features {U}: {f.height:,}")
            del x, recs, f, k
            gc.collect()
        del oof
        gc.collect()
        s2t = pl.concat(s2p, how="vertical_relaxed")
        del s2p
        kk = pl.concat(keys_out)
        assert kk.height == s2t.height and kk["s1_id"].equals(s2t["s1_id"]) and kk["y"].equals(s2t["y"])
        C.write_atomic(s2t, S1D / "s2_train.parquet")
        C.write_atomic(kk, S1D / "s2_keys.parquet")
        r.nums.update(rows=s2t.height, pos=int(s2t["y"].sum()))
        r.outs += [C.rel(S1D / "s2_train.parquet"), C.rel(S1D / "s2_keys.parquet")]
        C.res_set(["s2feat"], dict(r.nums))
        del s2t, kk
        gc.collect()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    a = ap.parse_args(argv)
    if a.stage == "pseudo":
        stage_pseudo()
    elif a.stage == "rows":
        stage_rows()
    elif a.stage == "s1":
        stage_s1()
    elif a.stage == "s2feat":
        stage_s2feat()
    elif a.stage == "all":
        stage_pseudo()
        stage_rows()
        stage_s1()
        stage_s2feat()
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
