"""France v4, steps 2-3: train v4 = the v3 recipe (src/france/v3_train.stage_train = v2 recipe on the FULL real training
set + synthetic FR_v2 folds 1-4) with the xlm-roberta-large cross-encoder features cexl / cexl_gap_q in place of
ce / ce_gap_q; evaluate; score test France; France thresholds.

  python -m src.france.v4_train train    --name v4 --tags FR_v2
  python -m src.france.v4_train eval     --name v4 --tags FR_v2,FR_b1     # real val (report only) + synthetic val
  python -m src.france.v4_train score    --name v4                        # test France
  python -m src.france.v4_train taus     --name v4 --tag FR_v2            # v2's rule
  python -m src.france.v4_train deployed --name v4 --tags FR_v2,FR_b1     # synthetic val at every model's deployed taus

train: stage 1 = v1 params (baseline_v1.lgb_params), early stop on 5% held-out training queries (sorted unique s1_id of
  real + synthetic, seed 0), then 4 OOF fold models (fold k model trained on every row with fold != k: real folds and
  synthetic hash folds alike) -> OOF scores; stage 2 = A3 recipe (lr 0.04, early stop on 10% held-out queries, refit
  1.1x) on the OOF rows with p >= P_FLOOR (stage-2 features per real universe / per synthetic tag), float32 matrices.
  Real rows: data_cache/v1/p/op_t03full/train_rows_<U>.parquet (folds 1-4) + sub1_sim + cexl / cexl_gap_q from
  data_cache/cexl/ce_extra_cexl.parquet (train rows = the other group's model = out of fold).  Synthetic rows:
  data_cache/fr/ovh/syn_FR_v2/rows.parquet (folds 1-4) + sub1_sim + cexl / cexl_gap_q from
  data_cache/cexl/cexl_syn_FR_v2.parquet (the other group's model).  Resumable (s1_meta.json).
  Models: data_cache/fr/v4/model_<name>/.
eval: REAL val fold 0 (t03 kept rows; cexl = mean of A and B): two-tau per country + held-out half + pooled rule (report
  only; v4 is used for France only).  Synthetic-France val (fold-0 queries; cexl = mean of A and B) of every tag: tuned
  two-tau, at the pooled rule, at v1.1's France rule.  The reference models v2 / b1 / v3 / t03full_ce are NOT re-scored:
  their final scores on the same val are read from data_cache/fr/v3/model_v3/synval_scores_<tag>[_<model>].parquet
  (written by v3_train eval / eval_compare) and re-reported with the same function.
score: test France (cached v1.1 kept pairs + sub1_sim + cexl from data_cache/cexl/cexl_test_France.parquet)
  -> data_cache/fr/v4/pred_test_France_<name>.parquet.
taus: v2's rule (syn-tuned on FR_v2 val unless it differs from pooled by < 1,000 test France pairs) -> taus_<name>.json.
deployed: synthetic-France val F of v4 at its deployed France taus and of v2 (0.50/0.75), b1 (0.45/0.73), v3 (0.57/0.73)
  at theirs.
Log: eda_outputs/11_france_v4.log; numbers: eda_outputs/11_france_v4_results.json.
"""
from __future__ import annotations

from src.france import v4_common as C  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.france import v2_train as V2T  # noqa: E402
from src.france import ovh_b_train as BT  # noqa: E402

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

C.repoint()                         # v2_train / ovh_b_train re-asserted their own log / results on import
SP = C.SP
FEAT = C.FEAT
K = C.K
CX = C.CX
DR = SP.REAL_P / "op_t03full"
REAL_U = ("US_A", "US_B", "IN")
V11_FR_TAU = BT.V11_FR_TAU
REF = {  # reference models: (synthetic-val score file suffix in data_cache/fr/v3/model_v3/, pooled rule, deployed taus)
    "v2": ("_v2", (0.50, 0.75), (0.50, 0.75)),
    "b1": ("_b1", (0.45, 0.73), (0.45, 0.73)),
    "v3": ("", (0.28, 0.53), (0.57, 0.73)),
    "t03full_ce": ("_t03full_ce", (0.57, 0.75), (0.57, 0.75)),
}


def mdir(name: str):
    d = C.V4 / f"model_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_models(name: str):
    """(m1, m2, L2, L3): stage-1 / stage-2 boosters and their feature lists (from the model files)."""
    import lightgbm as lgb
    d = mdir(name)
    m1 = lgb.Booster(model_file=str(d / "s1_full.txt"))
    m2 = lgb.Booster(model_file=str(d / "s2_model.txt"))
    return m1, m2, m1.feature_name(), m2.feature_name()


def _tr_path(name: str):
    """Temporary copy of the stage-1 row table (stage-2 inputs) in the scratch dir (not a deliverable)."""
    C.SCRATCH.mkdir(parents=True, exist_ok=True)
    return C.SCRATCH / f"train_rows_{name}.parquet"


def _meta(md):
    p = md / "s1_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _meta_set(md, **kw):
    m = _meta(md)
    m.update(kw)
    (md / "s1_meta.json").write_text(json.dumps(m, indent=1))


def train_s2_lowmem(path, feats: list[str], seed: int = 0, max_rounds: int = 4000, params: dict | None = None):
    """= v3_train.train_s2_lowmem (= run_stage2.train_s2 with float32 matrices, table dropped once X is built)."""
    import lightgbm as lgb
    import src.baseline_v1 as V
    from src.v1 import run_stage2 as RS
    params = dict(RS.LGB_PARAMS, seed=seed, **(params or {}))
    tr = pl.read_parquet(path, columns=list(dict.fromkeys(["s1_id", "y"] + feats)))
    hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.10, seed=seed)
    ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
    X = V.to_matrix(tr, feats)
    y = tr["y"].to_numpy()
    del tr, hold
    gc.collect()
    da = lgb.Dataset(X[~ho], y[~ho], feature_name=feats)
    dh = lgb.Dataset(X[ho], y[ho], reference=da, feature_name=feats)
    m = lgb.train(params, da, max_rounds, valid_sets=[dh],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    best = m.best_iteration
    hl = float(m.best_score["valid_0"]["binary_logloss"])
    del da, dh, m
    gc.collect()
    dall = lgb.Dataset(X, y, feature_name=feats)
    m2 = lgb.train(params, dall, int(best * 1.1))
    return m2, best, hl


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y.to_numpy(), s.to_numpy()))


# ---------------------------------------------------------------------------------------------------------------------
def load_train(tags: list[str], base: list[str], r=None) -> pl.DataFrame:
    """Real t03full training rows (folds 1-4, all 3 universes) + synthetic rows of tags (folds 1-4), with sub1_sim,
    cexl, cexl_gap_q; columns K + y + fold + tag + universe + base + [sub1_sim, cexl, cexl_gap_q]."""
    cxr = C.cx_table("real")
    parts = []
    keys = VF.name_keys("train")
    for U in REAL_U:
        x = pl.scan_parquet(DR / f"train_rows_{U}.parquet").filter(pl.col("fold") >= 1).select(
            K + ["y", "fold"] + base).collect()
        x = C.attach_cx(VF.attach(x, "train", keys), cxr)
        parts.append(x.with_columns(pl.col("y").cast(pl.Int8), pl.col("fold").cast(pl.Int16), tag=pl.lit("REAL"),
                                    universe=pl.lit(U)))
        if r is not None:
            r.nums[f"real_{U}_rows"] = x.height
            r.nums[f"real_{U}_cexl_auc"] = _auc(x["y"], x[CX])
        C.say(f"real {U}: {x.height:,} rows")
    del cxr, keys
    gc.collect()
    for tag in tags:
        x = pl.scan_parquet(C.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") >= 1).select(
            K + ["y", "fold"] + base).collect()
        x = C.attach_cx(VF.attach(x, tag), C.cx_table(tag))
        parts.append(x.with_columns(pl.col("y").cast(pl.Int8), pl.col("fold").cast(pl.Int16), tag=pl.lit(tag),
                                    universe=pl.lit(tag)))
        if r is not None:
            r.nums[f"{tag}_rows"] = x.height
            r.nums[f"{tag}_queries"] = x["s1_id"].n_unique()
            r.nums[f"{tag}_pos_rate"] = float(x["y"].mean())
            r.nums[f"{tag}_cexl_auc"] = _auc(x["y"], x[CX])
    tr = pl.concat(parts, how="vertical_relaxed")
    del parts
    gc.collect()
    return tr


def stage_train(tags: list[str], name: str, seed: int = 0):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    import src.baseline_v1 as V
    md = mdir(name)
    L2, L3, cols = C.feats()
    base = [c for c in cols if c != FEAT]
    meta = _meta(md)
    fp = {"tags": tags, "L2": L2, "L3": L3, "seed": seed, "real": "t03full", "cx": C.CX_FEATS}
    if meta.get("fp") != fp:
        meta = {"fp": fp}
        (md / "s1_meta.json").write_text(json.dumps(meta, indent=1))
    params = V.lgb_params()
    if not (meta.get("oof_done") and (md / "oof.parquet").exists()):
        with C.Run(f"[{name}] stage-1 (v3 recipe with cexl + cexl_gap_q instead of ce + ce_gap_q: {len(L2)} features) "
                   f"on REAL t03full train rows (all 1.76M training queries) + SYNTHETIC {tags} folds 1-4: early stop "
                   f"on 5% held-out training queries + 4 OOF fold models") as r:
            tr = load_train(tags, base, r)
            X = V.to_matrix(tr, L2)
            y = tr["y"].to_numpy().astype(np.float32)
            fold = tr["fold"].to_numpy()
            hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
            ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
            r.nums.update(rows=X.shape[0], queries=tr["s1_id"].n_unique(), pos=int(y.sum()), pos_rate=float(y.mean()),
                          n_feats=len(L2), threads=params.get("num_threads"), X_gb=round(X.nbytes / 1e9, 2))
            C.say(f"X {X.shape} {X.nbytes / 1e9:.1f} GB")
            # park the row table on disk for stage 2 (low commit charge), keep only the keys
            tr.write_parquet(_tr_path(name))
            keys = tr.select(*K, "y", "fold", "tag", "universe")
            del tr
            gc.collect()
            full = lgb.Dataset(X, y, feature_name=L2, free_raw_data=False, params=params).construct()
            if meta.get("best_iter") and (md / "s1_full.txt").exists():
                m = lgb.Booster(model_file=str(md / "s1_full.txt"))
                best = meta["best_iter"]
                C.say(f"full model loaded (best_iter {best})")
            else:
                t1 = time.time()
                m = lgb.train(params, full.subset(np.flatnonzero(~ho).astype(np.int32)), 4000,
                              valid_sets=[full.subset(np.flatnonzero(ho).astype(np.int32))],
                              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
                best = m.best_iteration or 4000
                m.save_model(str(md / "s1_full.txt"), num_iteration=best)
                _meta_set(md, best_iter=best, train_s=round(time.time() - t1),
                          holdout_logloss=float(m.best_score["valid_0"]["binary_logloss"]))
                m = lgb.Booster(model_file=str(md / "s1_full.txt"))
                C.say(f"full model: best_iter {best}, {time.time() - t1:.0f}s")
            meta = _meta(md)
            r.nums.update(best_iter=best, train_s=meta.get("train_s"), holdout_logloss=meta.get("holdout_logloss"))
            imp = pl.DataFrame({"feature": L2, "gain": m.feature_importance("gain")}).with_columns(
                share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
            imp.write_csv(md / "importance_s1.csv")
            names = imp["feature"].to_list()
            for f in [FEAT] + C.CX_FEATS:
                r.nums[f"{f}_gain_share"] = float(imp.filter(pl.col("feature") == f)["share"][0])
                r.nums[f"{f}_gain_rank"] = names.index(f) + 1
            p = np.full(X.shape[0], np.nan, np.float32)
            for k in (1, 2, 3, 4):
                fk = md / f"s1_fold{k}.txt"
                t1 = time.time()
                if meta.get(f"fold{k}_done") and fk.exists():
                    mk = lgb.Booster(model_file=str(fk))
                else:
                    mk = lgb.train(params, full.subset(np.flatnonzero(fold != k).astype(np.int32)), best)
                    mk.save_model(str(fk))
                    _meta_set(md, **{f"fold{k}_done": True, f"fold{k}_s": round(time.time() - t1)})
                te = fold == k
                p[te] = V.predict_np(mk, X[te])
                r.nums[f"oof_auc_f{k}"] = float(roc_auc_score(y[te], p[te]))
                C.say(f"fold {k}: {time.time() - t1:.0f}s auc {r.nums[f'oof_auc_f{k}']:.5f}")
                del mk
                gc.collect()
            assert not np.isnan(p).any()
            tagv = keys["tag"].to_numpy()
            for tg in np.unique(tagv):
                sel = tagv == tg
                r.nums[f"oof_auc_{tg}"] = float(roc_auc_score(y[sel], p[sel]))
            keys.with_columns(p=pl.Series(p)).write_parquet(md / "oof.parquet")
            _meta_set(md, oof_done=True)
            r.outs += [C.rel(md / "s1_full.txt"), C.rel(md) + "/s1_fold{1-4}.txt", C.rel(md / "oof.parquet")]
            del full, X, y, p, keys
            gc.collect()
        meta = _meta(md)
    if not (meta.get("s2feat_done") and (md / "s2_train.parquet").exists()):
        with C.Run(f"[{name}] stage-2 features on the OOF stage-1 scores (p >= P_FLOOR; per real universe / "
                   f"synthetic tag; real train records / synthetic records)") as r:
            from src.v1 import stage2 as S2
            oof = pl.read_parquet(md / "oof.parquet")
            if not _tr_path(name).exists():
                load_train(tags, base).write_parquet(_tr_path(name))
            s2p = []
            for U in list(REAL_U) + tags:
                k = oof.filter((pl.col("universe") == U) & (pl.col("p") >= V.P_FLOOR)).select(*K, "y", "fold", "tag", "p")
                tu = pl.scan_parquet(_tr_path(name)).filter(pl.col("universe") == U).select(
                    K + cols + C.CX_FEATS).collect()
                x = k.join(tu, on=K, how="left")
                del tu
                assert x[CX].null_count() == 0
                recs = V.load_recs("train", x["rec_id"]) if U in REAL_U else SP.load_syn_recs(U, x["rec_id"])
                f = S2.s2_features(V.s2_input(x), recs)
                for c in [FEAT] + C.CX_FEATS:
                    assert c in f.columns, c
                s2p.append(f.select(list(dict.fromkeys(["s1_id", "y", "tag"] + L3))))
                r.nums[f"{U}_s2_rows"] = f.height
                C.say(f"s2 features {U}: {f.height:,}")
                del x, recs, f, k
                gc.collect()
            del oof
            gc.collect()
            s2t = pl.concat(s2p, how="vertical_relaxed")
            del s2p
            s2t.write_parquet(md / "s2_train.parquet")
            _meta_set(md, s2feat_done=True)
            r.nums.update(rows=s2t.height, pos=int(s2t["y"].sum()))
            r.outs.append(C.rel(md / "s2_train.parquet"))
            del s2t
            gc.collect()
    meta = _meta(md)
    if not (meta.get("s2_done") and (md / "s2_model.txt").exists()):
        with C.Run(f"[{name}] stage-2 train (A3 recipe, lr 0.04, early stop 10% held-out queries, refit 1.1x; "
                   f"{len(L3)} feats; float32 matrices)") as r:
            s2t = pl.read_parquet(md / "s2_train.parquet", columns=["y"])
            t1 = time.time()
            m2, best2, hl = train_s2_lowmem(md / "s2_train.parquet", L3,
                                            params={"learning_rate": 0.04, "num_threads": V.N_THREADS})
            m2.save_model(str(md / "s2_model.txt"))
            imp2 = pl.DataFrame({"feature": L3, "gain": m2.feature_importance("gain")}).with_columns(
                share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
            imp2.write_csv(md / "importance_s2.csv")
            names = imp2["feature"].to_list()
            r.nums.update(rows=s2t.height, pos=int(s2t["y"].sum()), best_iter=best2, trees=m2.num_trees(),
                          holdout_logloss=hl, train_s=round(time.time() - t1))
            for f in [FEAT] + C.CX_FEATS:
                r.nums[f"{f}_gain_share"] = float(imp2.filter(pl.col("feature") == f)["share"][0])
                r.nums[f"{f}_gain_rank"] = names.index(f) + 1
            _meta_set(md, s2_done=True, s2_best=best2)
            r.outs.append(C.rel(md / "s2_model.txt"))
    C.res_set(["models", name], {"tags": tags, "features_s1": len(L2), "features_s2": len(L3),
                                 "added": [FEAT] + C.CX_FEATS, "real": "t03full (8.07M rows)"})


# ---------------------------------------------------------------------------------------------------------------------
def score_real_val(m1, m2, L2, L3):
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    keys = VF.name_keys("train")
    cxr = C.cx_table("real")
    va = V11.load_op_rows("t03", "val", V.L2_FEATS)
    va = C.attach_cx(VF.attach(va, "train", keys), cxr)
    pv = V.predict_np(m1, V.to_matrix(va, L2))
    vp = va.select(*K, "y", "universe", "country", "sub", "t").with_columns(p=pl.Series(pv))
    del va
    gc.collect()
    k = vp.filter(pl.col("p") >= V.P_FLOOR).select(*K, "y", "universe", "country", "sub", "p")
    x = V11._rows_for(k, V.L2_FEATS + V.T1Q_SRC)
    x = C.attach_cx(VF.attach(x, "train", keys), cxr)
    del cxr
    recs = V.load_recs("train", x["rec_id"])
    sc = V2T.score_rows(m1, m2, x.drop("p"), recs, L2, L3)
    s2 = sc.select(*K, "y", "p1", "p2").drop_nulls("p2")
    return V.l3_scores(vp.select(*K, "y", "p"), s2), vp


def syn_val_scores(tag: str, m1, m2, L2, L3):
    """(final scores of the fold-0 pairs, val entities, truth) of a synthetic universe; rows carry sub1_sim + cexl."""
    import src.baseline_v1 as V
    e = SP.syn_ents(tag, "val")
    truth = pl.read_parquet(C.syn_dir(tag) / "truth.parquet").join(e.select("s1_id"), on="s1_id", how="semi")
    cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
    x = pl.scan_parquet(C.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(K + ["y"] + cols).collect()
    x = C.attach_cx(VF.attach(x, tag), C.cx_table(tag))
    recs = SP.load_syn_recs(tag, x["rec_id"])
    sc = V2T.score_rows(m1, m2, x, recs, L2, L3)
    s2 = sc.select(*K, "y", "p1", "p2").drop_nulls("p2")
    return V.l3_scores(sc.select(*K, "y", pl.col("p1").alias("p")), s2), e, truth


def ref_scores(tag: str, model: str) -> pl.DataFrame:
    """Saved final scores of a reference model on the synthetic val of tag (data_cache/fr/v3/model_v3/)."""
    return pl.read_parquet(C.V3 / "model_v3" / f"synval_scores_{tag}{REF[model][0]}.parquet", columns=K + ["y", "p"])


def stage_eval(name: str, tags: list[str], compare: list[str], real: bool = True):
    import src.baseline_v1 as V
    from src.split import truth_pairs
    from src.v1 import run_stage2 as RS
    m1, m2, L2, L3 = load_models(name)
    pooled = None
    if real:
        with C.Run(f"[{name}] REAL val fold 0 (t03 kept rows = t03full's; cexl = mean of models A and B): two-tau per "
                   f"country tuned on full fold 0 (exact scorer) + held-out half + pooled rule; stage-1 only") as r:
            e = V.val_ents()
            truth = truth_pairs(e.select("s1_id"))
            pairs, vp = score_real_val(m1, m2, L2, L3)
            pairs = pairs.join(e.select("s1_id"), on="s1_id", how="semi")
            out = RS.full_eval(pairs, name, truth, e, detail=False)
            out["heldout"] = RS.heldout_half(pairs, truth, name)
            s1o = RS.full_eval(vp.select(*K, "y", "p"), f"{name} stage-1 only", truth, e, detail=False)
            out["stage1_only"] = {k: s1o[k] for k in ("mix", "US", "India", "US_A", "US_B")}
            pairs.write_parquet(mdir(name) / "realval_scores.parquet")
            C.res_set(["eval", name, "real_val"], out)
            pooled = (out["pooled"]["tau1"], out["pooled"]["tau2"])
            r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], US_A=out["US_A"], US_B=out["US_B"],
                          tau_US=str(out["tau_US"]), tau_India=str(out["tau_India"]), pooled=str(pooled),
                          heldout_applied_sub23=out["heldout"]["applied_sub23"]["mix"],
                          stage1_only_mix=out["stage1_only"]["mix"],
                          delta_vs_t03full_ce=out["mix"] - 0.98829, delta_vs_v11=out["mix"] - 0.98410)
            del pairs, vp
            gc.collect()
    if pooled is None:
        pr = C.res_get(["eval", name, "real_val", "pooled"])
        pooled = (pr["tau1"], pr["tau2"])
    with C.Run(f"[{name}] synthetic-France val (fold-0 queries of {tags}; cexl = mean of A and B): tuned two-tau, at the "
               f"pooled rule {pooled}, at v1.1's France rule; {compare} re-reported from their saved scores; v1.1 mirror") as r:
        for tag in tags:
            sc, es, ts = syn_val_scores(tag, m1, m2, L2, L3)
            o = BT.syn_val_report(sc, es, ts, pooled)
            sc.write_parquet(mdir(name) / f"synval_scores_{tag}.parquet")
            C.res_set(["eval", name, "syn_val", tag], o)
            r.nums.update({f"{tag}_tuned": o["tuned"]["f"], f"{tag}_tau": f"{o['tuned']['tau1']}/{o['tuned']['tau2']}",
                           f"{tag}_pooled_rule": o["pooled_rule"]["f"], f"{tag}_v11_fr_rule": o["v11_france_rule"]["f"],
                           f"{tag}_auc_p": _auc(sc["y"], sc["p"])})
            m = pl.read_parquet(C.syn_dir(tag) / "mirror.parquet").join(es.select("s1_id"), on="s1_id", how="semi")
            om = BT.syn_val_report(m.select(*K, "y", "p"), es, ts, V11_FR_TAU)
            C.res_set(["eval", "v11_mirror", "syn_val", tag], om)
            r.nums.update({f"{tag}_v11_tuned": om["tuned"]["f"], f"{tag}_v11_at_fr_rule": om["v11_france_rule"]["f"]})
            for cmp in compare:
                scc = ref_scores(tag, cmp)
                oc = BT.syn_val_report(scc, es, ts, REF[cmp][1])
                C.res_set(["eval", cmp, "syn_val", tag], oc)
                r.nums.update({f"{tag}_{cmp}_tuned": oc["tuned"]["f"],
                               f"{tag}_{cmp}_tau": f"{oc['tuned']['tau1']}/{oc['tuned']['tau2']}",
                               f"{tag}_{cmp}_pooled": oc["pooled_rule"]["f"],
                               f"{tag}_{cmp}_auc_p": _auc(scc["y"], scc["p"])})
            del sc
            gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
def stage_score(name: str):
    from src.france import ovh_b_test as BTst
    C.repoint()
    m1, m2, L2, L3 = load_models(name)
    with C.Run(f"[{name}] test France scores (cached v1.1 kept pairs + {FEAT} + cexl / cexl_gap_q from "
               f"cexl_test_France: S1 of groups A / B <- the other group's model, fold 0 <- mean; stage 1 + stage 2)") as r:
        t0 = time.time()
        rows = VF.attach(pl.read_parquet(BTst.ROWS), "test")
        rows = C.attach_cx(rows, C.cx_table("test_France"))
        recs = BTst.france_recs()
        outs = []
        for cc in V2T._query_chunks(rows, 60_000):
            sc = V2T.score_rows(m1, m2, cc, recs, L2, L3)
            outs.append(cc.select(*K, "pp", "rk_pp").join(sc.select(*K, "p1", "p2", "p"), on=K, how="left",
                                                          maintain_order="left"))
        o = pl.concat(outs)
        ref = pl.read_parquet(SP.REAL_P / "op_t03" / "pred_test_France.parquet", columns=K + ["p"])
        j = ref.join(o.select(*K, pn="p"), on=K, how="full", coalesce=True)
        assert j["pn"].is_null().sum() == 0 and j["p"].is_null().sum() == 0, "row set differs from v1.1's France file"
        path = C.V4 / f"pred_test_France_{name}.parquet"
        o.write_parquet(path, compression="zstd")
        r.nums.update(pairs=o.height, same_rows_as_v11=True, rescored=int(o["p2"].is_not_null().sum()),
                      mean_abs_dp_vs_v11=float((j["p"] - j["pn"]).abs().mean()), sec=round(time.time() - t0, 1))
        r.outs.append(C.rel(path))


def stage_taus(name: str, tag: str):
    ev = C.res_get(["eval", name])
    pooled = (float(ev["real_val"]["pooled"]["tau1"]), float(ev["real_val"]["pooled"]["tau2"]))
    syn = (float(ev["syn_val"][tag]["tuned"]["tau1"]), float(ev["syn_val"][tag]["tuned"]["tau2"]))
    with C.Run(f"[{name}] France taus: syn-tuned {syn} (synthetic val of {tag}) vs pooled {pooled} (real val) on the "
               f"test France scores, two-tau + one-owner; rule: syn-tuned unless < 1,000 pairs differ") as r:
        sc = pl.read_parquet(C.V4 / f"pred_test_France_{name}.parquet", columns=K + ["p"])
        ps, pp = V2T.two_tau_one_owner(sc, *syn), V2T.two_tau_one_owner(sc, *pooled)
        diff = ps.join(pp, on=K, how="anti").height + pp.join(ps, on=K, how="anti").height
        choice = "syn" if diff >= 1000 else "pooled"
        tau = syn if choice == "syn" else pooled
        out = dict(syn_tuned=syn, pooled=pooled, pairs_syn=ps.height, pairs_pooled=pp.height, pairs_differ=diff,
                   choice=choice, tau1=tau[0], tau2=tau[1],
                   syn_val_f=dict(tuned=ev["syn_val"][tag]["tuned"]["f"], pooled=ev["syn_val"][tag]["pooled_rule"]["f"]))
        (C.V4 / f"taus_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        C.res_set(["taus", name], out)
        r.nums.update(**{k: v for k, v in out.items() if k != "syn_val_f"})
        r.outs.append(C.rel(C.V4 / f"taus_{name}.json"))
        print(json.dumps(out, indent=1))


def stage_deployed(name: str, tags: list[str]):
    """Synthetic-France val F at each model's deployed France taus (v4: taus_<name>.json; references: REF)."""
    taus = json.loads((C.V4 / f"taus_{name}.json").read_text(encoding="utf-8"))
    dep = {name: (taus["tau1"], taus["tau2"])} | {m: REF[m][2] for m in ("v2", "b1", "v3", "t03full_ce")}
    with C.Run(f"[{name}] synthetic-France val at the deployed France taus {dep} (exact scorer, two-tau, as v3's "
               f"deployed_taus_syn_val)") as r:
        out = {"taus": {k: list(v) for k, v in dep.items()}, "f": {}}
        for tag in tags:
            es = SP.syn_ents(tag, "val")
            ts = pl.read_parquet(C.syn_dir(tag) / "truth.parquet").join(es.select("s1_id"), on="s1_id", how="semi")
            for m, t in dep.items():
                sc = (pl.read_parquet(mdir(name) / f"synval_scores_{tag}.parquet", columns=K + ["y", "p"]) if m == name
                      else ref_scores(tag, m))
                f = SP.tune_country(sc, es, ts, t)["f"]
                out["f"][f"{m}_{tag}"] = round(f, 5)
                r.nums[f"{m}_{tag}"] = f
        g = {tag: dict(v4=out["f"][f"{name}_{tag}"], v2=out["f"][f"v2_{tag}"], b1=out["f"][f"b1_{tag}"],
                       v4_minus_v2=round(out["f"][f"{name}_{tag}"] - out["f"][f"v2_{tag}"], 5),
                       v4_ge_v2=out["f"][f"{name}_{tag}"] >= out["f"][f"v2_{tag}"]) for tag in tags}
        out["gate_vs_v2"] = g
        out["gate_passed"] = all(v["v4_ge_v2"] for v in g.values())
        r.nums["gate_passed"] = out["gate_passed"]
        C.res_set(["eval", "deployed_taus_syn_val"], out)
        print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--name", default="v4")
    ap.add_argument("--tags", default="FR_v2")
    ap.add_argument("--tag", default="FR_v2")
    ap.add_argument("--compare", default="v2,b1,v3,t03full_ce")
    ap.add_argument("--no-real", action="store_true")
    a = ap.parse_args(argv)
    tags = a.tags.split(",")
    if a.stage == "train":
        stage_train(tags, a.name)
    elif a.stage == "eval":
        stage_eval(a.name, tags, [c for c in a.compare.split(",") if c], real=not a.no_real)
    elif a.stage == "score":
        stage_score(a.name)
    elif a.stage == "taus":
        stage_taus(a.name, a.tag)
    elif a.stage == "deployed":
        stage_deployed(a.name, tags)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
