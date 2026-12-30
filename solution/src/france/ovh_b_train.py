"""France overhaul B, step 3-4: retrain the v1.1 matcher on REAL train + SYNTHETIC France, evaluate.

  python -m src.france.ovh_b_train train --name b1 --tags FR_b1 [--n_q 0] [--no-real]
  python -m src.france.ovh_b_train eval  --name b1 --tags FR_b1
  python -m src.france.ovh_b_train mirror --tags FR_b1        # unchanged v1.1 on the synthetic-France val

train = the v1.1 recipe (src/baseline_v11.stage_train_s1 + stage_s2) on the union of
  * REAL rows: v1.1 t03 kept training rows (400K train-role queries of US_A / US_B / IN, folds 1-4, OOF-pruned), and
  * SYNTHETIC France rows: folds 1-4 queries of the synthetic France universe (hash folds of the TEST France S1;
    fold 0 = synthetic-France-val is never trained on), kept by the real v1.1 pruner (t03, cap 10).
Stage 1: 72 features, v1 params, early stop on 5 % held-out training queries, + 4 OOF fold models (fold k model
trained on every row with fold != k: real folds and synthetic-France hash folds alike), OOF scores feed stage 2.
Stage 2: A3 recipe (lr 0.04, early stop on 10 % held-out training queries, refit at 1.1x) on the OOF-based stage-2
features (record strings: real train records / synthetic records).  The pruner is NOT retrained (real v1.1 pruner),
so every candidate set (val, test, synthetic) is unchanged.
eval = real val fold 0 (cached v1.1 kept rows), two-tau per country tuned on full fold 0 + held-out half + pooled
rule; synthetic-France-val (fold-0 queries of the synthetic France universe): tuned, at the pooled rule, at v1.1's
France rule; the same for v1.1 (mirror).
Models: data_cache/fr/ovh/b/model_<name>/.  Log: eda_outputs/07_france_overhaul/b_retrain.log.
"""
from __future__ import annotations

from src.france import ovh_b_common as BC  # noqa: I001

import argparse  # noqa: E402
import gc  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

SP = BC.SP
V11_FR_TAU = (0.49, 0.74)


def mdir(name: str):
    d = BC.BW / f"model_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_train(tags: list[str], name: str, n_q: int = 0, with_real: bool = True, seed: int = 0):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.v1 import run_stage2 as RS
    from src.v1 import stage2 as S2
    md = mdir(name)
    L2, L3 = V.L2_FEATS, V.L3_FEATS
    cols = list(dict.fromkeys(L2 + V.T1Q_SRC))
    with BC.Run(f"[{name}] stage-1 (v1.1 recipe) on {'REAL t03 train rows + ' if with_real else ''}SYNTHETIC "
                f"{tags} folds 1-4 ({'all' if not n_q else f'{n_q:,}'} queries each): early stop on 5% held-out "
                f"training queries + 4 OOF fold models") as r:
        parts = []
        if with_real:
            xr = V11.load_op_rows("t03", "train", cols).select(["s1_id", "rec_id", "y", "fold"] + cols)
            parts.append(xr.with_columns(pl.col("y").cast(pl.Int8), tag=pl.lit("REAL")))
            r.nums["real_rows"] = xr.height
            del xr
        for tag in tags:
            x = pl.scan_parquet(SP.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") >= 1).select(
                ["s1_id", "rec_id", "y", "fold"] + cols).collect()
            if n_q:
                q = x.select("s1_id").unique().sort("s1_id").sample(n=min(n_q, x["s1_id"].n_unique()), seed=seed)
                x = x.join(q, on="s1_id", how="semi")
            parts.append(x.with_columns(pl.col("y").cast(pl.Int8), pl.col("fold").cast(pl.Int16), tag=pl.lit(tag)))
            r.nums[f"{tag}_rows"] = x.height
            r.nums[f"{tag}_queries"] = x["s1_id"].n_unique()
            r.nums[f"{tag}_pos_rate"] = float(x["y"].mean())
        tr = pl.concat(parts, how="vertical_relaxed")
        del parts
        gc.collect()
        X = V.to_matrix(tr, L2)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        params = V.lgb_params()
        hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        r.nums.update(rows=X.shape[0], queries=tr["s1_id"].n_unique(), pos=int(y.sum()), pos_rate=float(y.mean()))
        full = lgb.Dataset(X, y, feature_name=L2, free_raw_data=False, params=params).construct()
        t1 = time.time()
        m = lgb.train(params, full.subset(np.flatnonzero(~ho).astype(np.int32)), 4000,
                      valid_sets=[full.subset(np.flatnonzero(ho).astype(np.int32))],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        best = m.best_iteration or 4000
        m.save_model(str(md / "s1_full.txt"))
        r.nums.update(best_iter=best, train_s=round(time.time() - t1),
                      holdout_logloss=float(m.best_score["valid_0"]["binary_logloss"]))
        pl.DataFrame({"feature": L2, "gain": m.feature_importance("gain", iteration=best)}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True).write_csv(
            md / "importance_s1.csv")
        p = np.full(X.shape[0], np.nan, np.float32)
        for k in (1, 2, 3, 4):
            mk = lgb.train(params, full.subset(np.flatnonzero(fold != k).astype(np.int32)), best)
            mk.save_model(str(md / f"s1_fold{k}.txt"))
            te = fold == k
            p[te] = V.predict_np(mk, X[te])
            r.nums[f"oof_auc_f{k}"] = float(roc_auc_score(y[te], p[te]))
        assert not np.isnan(p).any()
        tagv = tr["tag"].to_numpy()
        for tg in np.unique(tagv):
            sel = tagv == tg
            r.nums[f"oof_auc_{tg}"] = float(roc_auc_score(y[sel], p[sel]))
        oof = tr.select("s1_id", "rec_id", "y", "fold", "tag").with_columns(p=pl.Series(p))
        oof.write_parquet(md / "oof.parquet")
        r.outs += [BC.rel(md / "s1_full.txt"), BC.rel(md) + "/s1_fold{1-4}.txt", BC.rel(md / "oof.parquet")]
        del full, X
        gc.collect()
    with BC.Run(f"[{name}] stage-2 features on the OOF stage-1 scores (real train records / synthetic records) + "
                f"stage-2 train (A3 recipe, lr 0.04, early stop 10% held-out queries, refit 1.1x)") as r:
        s2p = []
        for tag in (["REAL"] if with_real else []) + tags:
            k = oof.filter((pl.col("tag") == tag) & (pl.col("p") >= V.P_FLOOR))
            x = k.join(tr.filter(pl.col("tag") == tag).select(["s1_id", "rec_id"] + cols), on=["s1_id", "rec_id"],
                       how="left")
            recs = V.load_recs("train", x["rec_id"]) if tag == "REAL" else SP.load_syn_recs(tag, x["rec_id"])
            f = S2.s2_features(V.s2_input(x), recs)
            s2p.append(f.with_columns(tag=pl.lit(tag)))
            r.nums[f"{tag}_s2_rows"] = f.height
            del x, recs, f
            gc.collect()
        s2t = pl.concat(s2p, how="vertical_relaxed")
        del s2p, tr
        gc.collect()
        m2, best2 = RS.train_s2(s2t, L3, params={"learning_rate": 0.04, "num_threads": V.N_THREADS},
                                max_rounds=4000)
        m2.save_model(str(md / "s2_model.txt"))
        r.nums.update(rows=s2t.height, pos=int(s2t["y"].sum()), best_iter=best2, trees=m2.num_trees())
        r.outs += [BC.rel(md / "s2_model.txt")]
    BC.res_set(["models", name], {"tags": tags, "n_q": n_q, "with_real": with_real})


def syn_val_scores(tag: str, m1, m2) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Final scores of a model pair on the synthetic val (fold-0 queries) of a synthetic universe."""
    import src.baseline_v1 as V
    from src.v1 import stage2 as S2
    e = SP.syn_ents(tag, "val")
    truth = pl.read_parquet(SP.syn_dir(tag) / "truth.parquet").join(e.select("s1_id"), on="s1_id", how="semi")
    cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
    x = pl.scan_parquet(SP.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(
        ["s1_id", "rec_id", "y"] + cols).collect()
    x = x.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(x, V.L2_FEATS))))
    k = x.filter(pl.col("p") >= V.P_FLOOR)
    recs = SP.load_syn_recs(tag, k["rec_id"])
    f = S2.s2_features(V.s2_input(k), recs)
    s2 = f.select("s1_id", "rec_id", "y", p1="p").with_columns(
        p2=pl.Series(V.predict_np(m2, V.to_matrix(f, V.L3_FEATS))))
    return V.l3_scores(x.select("s1_id", "rec_id", "y", "p"), s2), e, truth


def syn_val_report(sc: pl.DataFrame, e: pl.DataFrame, truth: pl.DataFrame, pooled: tuple) -> dict:
    from src.scorer import per_entity_f05
    out = {"tuned": SP.tune_country(sc, e, truth), "pooled_rule": SP.tune_country(sc, e, truth, pooled),
           "v11_france_rule": SP.tune_country(sc, e, truth, V11_FR_TAU)}
    out["ceiling"] = float(per_entity_f05(sc.filter(pl.col("y") == 1), truth, e.select("s1_id"))["f"].mean())
    out["cands_per_s1"] = sc.height / e.height
    out["singleton_share"] = float((e["t"] == 0).mean())
    return out


def stage_mirror(tags: list[str]):
    """Unchanged v1.1 (op t03) on the synthetic val: mirror.parquet already holds v1.1's p for every kept pair."""
    with BC.Run(f"mirror: unchanged v1.1 (op t03) on the synthetic val of {tags} (fold-0 queries): tuned two-tau, "
                f"v1.1's France rule {V11_FR_TAU}; ceiling; prediction profile") as r:
        for tag in tags:
            e = SP.syn_ents(tag, "val")
            truth = pl.read_parquet(SP.syn_dir(tag) / "truth.parquet").join(e.select("s1_id"), on="s1_id", how="semi")
            m = pl.read_parquet(SP.syn_dir(tag) / "mirror.parquet").join(e.select("s1_id"), on="s1_id", how="semi")
            out = syn_val_report(m.select("s1_id", "rec_id", "y", "p"), e, truth, V11_FR_TAU)
            BC.res_set(["mirror", tag], out)
            r.nums.update({f"{tag}_tuned": out["tuned"]["f"],
                           f"{tag}_tau": f"{out['tuned']['tau1']}/{out['tuned']['tau2']}",
                           f"{tag}_at_v11_fr_rule": out["v11_france_rule"]["f"], f"{tag}_ceiling": out["ceiling"],
                           f"{tag}_cands": out["cands_per_s1"], f"{tag}_singletons": out["singleton_share"]})


def stage_eval(name: str, tags: list[str]):
    import lightgbm as lgb
    import src.baseline_v1 as V
    from src.split import truth_pairs
    from src.v1 import run_stage2 as RS
    md = mdir(name)
    m1 = lgb.Booster(model_file=str(md / "s1_full.txt"))
    m2 = lgb.Booster(model_file=str(md / "s2_model.txt"))
    with BC.Run(f"[{name}] REAL val fold 0 (cached v1.1 kept rows t03, 4.57/S1): two-tau per country tuned on full "
                f"fold 0 (exact scorer) + held-out half + pooled rule; stage-1 only") as r:
        e = V.val_ents()
        truth = truth_pairs(e.select("s1_id"))
        pairs, vp = SP.score_real_val(m1, m2)
        pairs = pairs.join(e.select("s1_id"), on="s1_id", how="semi")
        out = RS.full_eval(pairs, f"{name}", truth, e, detail=False)
        out["heldout"] = RS.heldout_half(pairs, truth, f"{name}")
        s1o = RS.full_eval(vp.select("s1_id", "rec_id", "y", "p"), f"{name} stage-1 only", truth, e, detail=False)
        out["stage1_only"] = {k: s1o[k] for k in ("mix", "US", "India", "US_A", "US_B")}
        fixed = {"US": dict(tau1=0.58, tau2=0.75, tau=0.58), "India": dict(tau1=0.49, tau2=0.73, tau=0.49)}
        rf = RS.tune(pairs, e, truth, f"{name} at v1.1 thresholds", fixed=fixed)
        rf.pop("_pe", None)
        out["at_v11_tau"] = RS.summarize(rf)
        pairs.write_parquet(md / "realval_scores.parquet")
        BC.res_set(["eval", name, "real_val"], out)
        pooled = (out["pooled"]["tau1"], out["pooled"]["tau2"])
        r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], US_A=out["US_A"], US_B=out["US_B"],
                      tau_US=str(out["tau_US"]), tau_India=str(out["tau_India"]), pooled=str(pooled),
                      heldout_applied_sub23=out["heldout"]["applied_sub23"]["mix"],
                      stage1_only_mix=out["stage1_only"]["mix"], at_v11_tau_mix=out["at_v11_tau"]["mix"],
                      delta_vs_v11=out["mix"] - 0.98410)
    with BC.Run(f"[{name}] synthetic-France val (fold-0 queries of {tags}): tuned two-tau, at the model's pooled "
                f"rule, at v1.1's France rule") as r:
        for tag in tags:
            sc, es, ts = syn_val_scores(tag, m1, m2)
            o = syn_val_report(sc, es, ts, pooled)
            sc.write_parquet(md / f"synval_scores_{tag}.parquet")
            BC.res_set(["eval", name, "syn_val", tag], o)
            r.nums.update({f"{tag}_tuned": o["tuned"]["f"], f"{tag}_tau": f"{o['tuned']['tau1']}/{o['tuned']['tau2']}",
                           f"{tag}_pooled_rule": o["pooled_rule"]["f"], f"{tag}_v11_fr_rule": o["v11_france_rule"]["f"]})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--name", default="b1")
    ap.add_argument("--tags", default="FR_b1")
    ap.add_argument("--n_q", type=int, default=0)
    ap.add_argument("--no-real", action="store_true")
    a = ap.parse_args(argv)
    tags = a.tags.split(",")
    if a.stage == "train":
        stage_train(tags, a.name, n_q=a.n_q, with_real=not a.no_real)
    elif a.stage == "eval":
        stage_eval(a.name, tags)
    elif a.stage == "mirror":
        stage_mirror(tags)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
