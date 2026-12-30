"""France v2, steps 3-4: train v2 = the b1 recipe (src/france/ovh_b_train) + the `sub1_sim` feature on REAL t03
training rows + SYNTHETIC syn_FR_v2 rows (folds 1-4); evaluate; France thresholds; score test France.

  python -m src.france.v2_train train --name v2 --tags FR_v2
  python -m src.france.v2_train eval  --name v2 --tags FR_v2,FR_b1 [--compare b1]
  python -m src.france.v2_train score --name v2
  python -m src.france.v2_train taus  --name v2 --tag FR_v2

train: exactly ovh_b_train.stage_train with L2V2 = v1.1's 72 stage-1 features + sub1_sim and L3V2 = v1.1's stage-2
  list + sub1_sim.  Stage 1: v1 params, early stop on 5 % held-out training queries, 4 OOF fold models (fold k model
  trained on every row with fold != k, real folds and synthetic hash folds alike); OOF scores feed stage 2 (A3
  recipe, lr 0.04, early stop on 10 % held-out queries, refit 1.1x).  Pruner unchanged (real v1.1 pruner), so every
  candidate set is v1.1's.  sub1_sim is attached to every row set by the same function (src/france/v2_feat.attach)
  from the name keys of its source (normx_train_* / syn_<tag>/v1/normx_test_* / normx_test_*).
  Models: data_cache/fr/v2/model_<name>/.
eval: REAL val fold 0 (cached v1.1 kept rows, t03): two-tau per country tuned on full fold 0 (exact scorer) +
  held-out half + pooled rule + at v1.1's thresholds; synthetic-France val (fold-0 queries) of every tag: tuned
  two-tau (the syn-tuned France taus), at the pooled rule, at v1.1's France rule; the same for the unchanged v1.1
  (mirror) and, with --compare, for another model dir of B (e.g. b1) on the same synthetic val.
score: test France (cached v1.1 kept pairs data_cache/fr/ovh/b/test_France_rows.parquet + sub1_sim) ->
  data_cache/fr/v2/pred_test_France_<name>.parquet (s1_id, rec_id, pp, rk_pp, p1, p2, p).
taus: syn-tuned (synthetic-France v2 val) vs pooled (real val) France taus applied to the test scores (two-tau +
  one-owner): pair difference; rule: syn-tuned unless it differs from pooled by < 1,000 France pairs ->
  data_cache/fr/v2/taus_<name>.json.
Log: eda_outputs/08_france_v2.log; numbers: eda_outputs/08_france_v2_results.json.
"""
from __future__ import annotations

from src.france import v2_common as VC  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.france import ovh_b_train as BT  # noqa: E402

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

SP = VC.SP
SP.LOG, SP.RES = VC.LOG, VC.RES          # re-assert after every import
FEAT = VC.FEAT
K = ["s1_id", "rec_id"]
V11_FR_TAU = BT.V11_FR_TAU


def mdir(name: str):
    d = VC.V2 / f"model_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _models(name: str):
    import lightgbm as lgb
    d = mdir(name) if (VC.V2 / f"model_{name}" / "s1_full.txt").exists() else VC.BC.BW / f"model_{name}"
    return lgb.Booster(model_file=str(d / "s1_full.txt")), lgb.Booster(model_file=str(d / "s2_model.txt"))


def score_rows(m1, m2, x: pl.DataFrame, recs: pl.DataFrame, L2: list[str], L3: list[str]) -> pl.DataFrame:
    """Final scores (s1_id, rec_id, [y], p1, p2, p) of a model pair on rows x that carry every column of L2 + T1Q."""
    import src.baseline_v1 as V
    from src.v1 import stage2 as S2
    x = x.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(x, L2)), dtype=pl.Float64))
    f2 = S2.s2_features(V.s2_input(x.filter(pl.col("p") >= V.P_FLOOR)), recs)
    f2 = f2.select(*K, p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, L3))))
    keep = [c for c in ("y",) if c in x.columns]
    return (x.select(*K, *keep, p1="p").join(f2, on=K, how="left", maintain_order="left")
            .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3)))


# ---------------------------------------------------------------------------------------------------------------------
def stage_train(tags: list[str], name: str, seed: int = 0):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.v1 import run_stage2 as RS
    from src.v1 import stage2 as S2
    md = mdir(name)
    L2, L3, cols = VC.feats()
    base = [c for c in cols if c != FEAT]
    with VC.Run(f"[{name}] stage-1 (b1 recipe + {FEAT}: {len(L2)} features) on REAL t03 train rows + SYNTHETIC "
                f"{tags} folds 1-4: early stop on 5% held-out training queries + 4 OOF fold models") as r:
        parts = []
        xr = V11.load_op_rows("t03", "train", base).select(K + ["y", "fold"] + base)
        xr = VF.attach(xr, "train")
        parts.append(xr.with_columns(pl.col("y").cast(pl.Int8), tag=pl.lit("REAL")))
        r.nums["real_rows"] = xr.height
        r.nums[f"real_{FEAT}_share"] = float((xr[FEAT] >= 0).mean())
        del xr
        for tag in tags:
            x = pl.scan_parquet(VC.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") >= 1).select(
                K + ["y", "fold"] + base).collect()
            x = VF.attach(x, tag)
            parts.append(x.with_columns(pl.col("y").cast(pl.Int8), pl.col("fold").cast(pl.Int16), tag=pl.lit(tag)))
            r.nums[f"{tag}_rows"] = x.height
            r.nums[f"{tag}_queries"] = x["s1_id"].n_unique()
            r.nums[f"{tag}_pos_rate"] = float(x["y"].mean())
            r.nums[f"{tag}_{FEAT}_share"] = float((x[FEAT] >= 0).mean())
            r.nums[f"{tag}_{FEAT}_lt50_pos_rate"] = float(x.filter((pl.col(FEAT) >= 0) & (pl.col(FEAT) < 50))["y"].mean())
        tr = pl.concat(parts, how="vertical_relaxed")
        del parts
        gc.collect()
        X = V.to_matrix(tr, L2)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        params = V.lgb_params()
        hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        r.nums.update(rows=X.shape[0], queries=tr["s1_id"].n_unique(), pos=int(y.sum()), pos_rate=float(y.mean()),
                      n_feats=len(L2), threads=params.get("num_threads"))
        full = lgb.Dataset(X, y, feature_name=L2, free_raw_data=False, params=params).construct()
        t1 = time.time()
        m = lgb.train(params, full.subset(np.flatnonzero(~ho).astype(np.int32)), 4000,
                      valid_sets=[full.subset(np.flatnonzero(ho).astype(np.int32))],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        best = m.best_iteration or 4000
        m.save_model(str(md / "s1_full.txt"))
        r.nums.update(best_iter=best, train_s=round(time.time() - t1),
                      holdout_logloss=float(m.best_score["valid_0"]["binary_logloss"]))
        imp = pl.DataFrame({"feature": L2, "gain": m.feature_importance("gain", iteration=best)}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        imp.write_csv(md / "importance_s1.csv")
        r.nums[f"{FEAT}_gain_share"] = float(imp.filter(pl.col("feature") == FEAT)["share"][0])
        r.nums[f"{FEAT}_gain_rank"] = int(imp["feature"].to_list().index(FEAT)) + 1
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
        oof = tr.select(*K, "y", "fold", "tag").with_columns(p=pl.Series(p))
        oof.write_parquet(md / "oof.parquet")
        r.outs += [VC.rel(md / "s1_full.txt"), VC.rel(md) + "/s1_fold{1-4}.txt", VC.rel(md / "oof.parquet")]
        del full, X
        gc.collect()
    with VC.Run(f"[{name}] stage-2 features on the OOF stage-1 scores (real train records / synthetic records) + "
                f"stage-2 train (A3 recipe, lr 0.04, early stop 10% held-out queries, refit 1.1x; {len(L3)} feats)") as r:
        s2p = []
        for tag in ["REAL"] + tags:
            k = oof.filter((pl.col("tag") == tag) & (pl.col("p") >= V.P_FLOOR))
            x = k.join(tr.filter(pl.col("tag") == tag).select(K + cols), on=K, how="left")
            recs = V.load_recs("train", x["rec_id"]) if tag == "REAL" else SP.load_syn_recs(tag, x["rec_id"])
            f = S2.s2_features(V.s2_input(x), recs)
            assert FEAT in f.columns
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
        imp2 = pl.DataFrame({"feature": L3, "gain": m2.feature_importance("gain")}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        imp2.write_csv(md / "importance_s2.csv")
        r.nums.update(rows=s2t.height, pos=int(s2t["y"].sum()), best_iter=best2, trees=m2.num_trees(),
                      **{f"{FEAT}_gain_share": float(imp2.filter(pl.col("feature") == FEAT)["share"][0])})
        r.outs += [VC.rel(md / "s2_model.txt")]
    VC.res_set(["models", name], {"tags": tags, "features": len(L2), "feature_added": FEAT})


# ---------------------------------------------------------------------------------------------------------------------
def score_real_val(m1, m2, L2, L3, with_feat: bool = True):
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    va = V11.load_op_rows("t03", "val", V.L2_FEATS)
    keys = VF.name_keys("train")
    if with_feat:
        va = VF.attach(va, "train", keys)
    pv = V.predict_np(m1, V.to_matrix(va, L2))
    vp = va.select(*K, "y", "universe", "country", "sub", "t").with_columns(p=pl.Series(pv))
    k = vp.filter(pl.col("p") >= V.P_FLOOR).select(*K, "y", "universe", "country", "sub", "p")
    x = V11._rows_for(k, V.L2_FEATS + V.T1Q_SRC)
    if with_feat:
        x = VF.attach(x, "train", keys)
    recs = V.load_recs("train", x["rec_id"])
    sc = score_rows(m1, m2, x.drop("p"), recs, L2, L3)
    s2 = sc.select(*K, "y", "p1", "p2").drop_nulls("p2")
    return V.l3_scores(vp.select(*K, "y", "p"), s2), vp


def syn_val_scores(tag: str, m1, m2, L2, L3, with_feat: bool = True):
    import src.baseline_v1 as V
    e = SP.syn_ents(tag, "val")
    truth = pl.read_parquet(VC.syn_dir(tag) / "truth.parquet").join(e.select("s1_id"), on="s1_id", how="semi")
    cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
    x = pl.scan_parquet(VC.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(K + ["y"] + cols).collect()
    if with_feat:
        x = VF.attach(x, tag)
    recs = SP.load_syn_recs(tag, x["rec_id"])
    sc = score_rows(m1, m2, x, recs, L2, L3)
    s2 = sc.select(*K, "y", "p1", "p2").drop_nulls("p2")
    return V.l3_scores(sc.select(*K, "y", pl.col("p1").alias("p")), s2), e, truth


def stage_eval(name: str, tags: list[str], compare: list[str]):
    import src.baseline_v1 as V
    from src.split import truth_pairs
    from src.v1 import run_stage2 as RS
    L2, L3, _ = VC.feats()
    m1, m2 = _models(name)
    with VC.Run(f"[{name}] REAL val fold 0 (cached v1.1 kept rows t03): two-tau per country tuned on full fold 0 "
                f"(exact scorer) + held-out half + pooled rule + at v1.1 taus; stage-1 only") as r:
        e = V.val_ents()
        truth = truth_pairs(e.select("s1_id"))
        pairs, vp = score_real_val(m1, m2, L2, L3)
        pairs = pairs.join(e.select("s1_id"), on="s1_id", how="semi")
        out = RS.full_eval(pairs, name, truth, e, detail=False)
        out["heldout"] = RS.heldout_half(pairs, truth, name)
        s1o = RS.full_eval(vp.select(*K, "y", "p"), f"{name} stage-1 only", truth, e, detail=False)
        out["stage1_only"] = {k: s1o[k] for k in ("mix", "US", "India", "US_A", "US_B")}
        fixed = {"US": dict(tau1=0.58, tau2=0.75, tau=0.58), "India": dict(tau1=0.49, tau2=0.73, tau=0.49)}
        rf = RS.tune(pairs, e, truth, f"{name} at v1.1 thresholds", fixed=fixed)
        rf.pop("_pe", None)
        out["at_v11_tau"] = RS.summarize(rf)
        pairs.write_parquet(mdir(name) / "realval_scores.parquet")
        VC.res_set(["eval", name, "real_val"], out)
        pooled = (out["pooled"]["tau1"], out["pooled"]["tau2"])
        r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], US_A=out["US_A"], US_B=out["US_B"],
                      tau_US=str(out["tau_US"]), tau_India=str(out["tau_India"]), pooled=str(pooled),
                      heldout_applied_sub23=out["heldout"]["applied_sub23"]["mix"],
                      stage1_only_mix=out["stage1_only"]["mix"], at_v11_tau_mix=out["at_v11_tau"]["mix"],
                      delta_vs_v11=out["mix"] - 0.98410, delta_US=out["US"] - 0.98700,
                      delta_India=out["India"] - 0.98170)
    with VC.Run(f"[{name}] synthetic-France val (fold-0 queries of {tags}): tuned two-tau (= syn-tuned France taus), "
                f"at the pooled rule, at v1.1's France rule; mirror v1.1 and {compare} on the same val") as r:
        import src.baseline_v1 as V
        for tag in tags:
            sc, es, ts = syn_val_scores(tag, m1, m2, L2, L3)
            o = BT.syn_val_report(sc, es, ts, pooled)
            sc.write_parquet(mdir(name) / f"synval_scores_{tag}.parquet")
            VC.res_set(["eval", name, "syn_val", tag], o)
            r.nums.update({f"{tag}_tuned": o["tuned"]["f"], f"{tag}_tau": f"{o['tuned']['tau1']}/{o['tuned']['tau2']}",
                           f"{tag}_pooled_rule": o["pooled_rule"]["f"], f"{tag}_v11_fr_rule": o["v11_france_rule"]["f"]})
            # unchanged v1.1 on this synthetic val (mirror.parquet holds its scores for every kept pair)
            m = pl.read_parquet(VC.syn_dir(tag) / "mirror.parquet").join(es.select("s1_id"), on="s1_id", how="semi")
            om = BT.syn_val_report(m.select(*K, "y", "p"), es, ts, V11_FR_TAU)
            VC.res_set(["eval", "v11_mirror", "syn_val", tag], om)
            r.nums.update({f"{tag}_v11_tuned": om["tuned"]["f"], f"{tag}_v11_at_fr_rule": om["v11_france_rule"]["f"]})
            for cmp in compare:
                c1, c2 = _models(cmp)
                scc, _, _ = syn_val_scores(tag, c1, c2, V.L2_FEATS, V.L3_FEATS, with_feat=False)
                oc = BT.syn_val_report(scc, es, ts, (0.45, 0.73))
                VC.res_set(["eval", cmp, "syn_val", tag], oc)
                r.nums.update({f"{tag}_{cmp}_tuned": oc["tuned"]["f"], f"{tag}_{cmp}_pooled": oc["pooled_rule"]["f"]})


# ---------------------------------------------------------------------------------------------------------------------
def stage_score(name: str):
    from src.france import ovh_b_test as BTst
    SP.LOG, SP.RES = VC.LOG, VC.RES
    L2, L3, _ = VC.feats()
    m1, m2 = _models(name)
    with VC.Run(f"[{name}] test France scores (cached v1.1 kept pairs + {FEAT}; stage 1 + stage 2)") as r:
        t0 = time.time()
        rows = VF.attach(pl.read_parquet(BTst.ROWS), "test")
        recs = BTst.france_recs()
        outs = []
        for cc in _query_chunks(rows, 60_000):
            sc = score_rows(m1, m2, cc, recs, L2, L3)
            outs.append(cc.select(*K, "pp", "rk_pp").join(sc.select(*K, "p1", "p2", "p"), on=K, how="left",
                                                          maintain_order="left"))
        o = pl.concat(outs)
        ref = pl.read_parquet(SP.REAL_P / "op_t03" / "pred_test_France.parquet", columns=K + ["p"])
        j = ref.join(o.select(*K, pn="p"), on=K, how="full", coalesce=True)
        assert j["pn"].is_null().sum() == 0 and j["p"].is_null().sum() == 0, "row set differs from v1.1's France file"
        path = VC.V2 / f"pred_test_France_{name}.parquet"
        o.write_parquet(path, compression="zstd")
        r.nums.update(pairs=o.height, same_rows_as_v11=True, rescored=int(o["p2"].is_not_null().sum()),
                      mean_abs_dp_vs_v11=float((j["p"] - j["pn"]).abs().mean()), sec=round(time.time() - t0, 1))
        r.outs.append(VC.rel(path))


def _query_chunks(rows: pl.DataFrame, n_q: int):
    rows = rows.with_columns(q=(pl.col("s1_id") != pl.col("s1_id").shift(1)).fill_null(True).cast(pl.Int64).cum_sum())
    assert rows["q"].n_unique() == rows["s1_id"].n_unique(), "rows of a query are not contiguous"
    nq = int(rows["q"].max())
    for a in range(1, nq + 1, n_q):
        yield rows.filter((pl.col("q") >= a) & (pl.col("q") < a + n_q)).drop("q")


# ---------------------------------------------------------------------------------------------------------------------
def two_tau_one_owner(sc: pl.DataFrame, tau1: float, tau2: float) -> pl.DataFrame:
    from src.france.ovh_b_profile import two_tau_one_owner as tt
    return tt(sc, tau1, tau2, True)[0]


def stage_taus(name: str, tag: str):
    res = json.loads(VC.RES.read_text(encoding="utf-8"))
    ev = res["eval"][name]
    pooled = (float(ev["real_val"]["pooled"]["tau1"]), float(ev["real_val"]["pooled"]["tau2"]))
    syn = (float(ev["syn_val"][tag]["tuned"]["tau1"]), float(ev["syn_val"][tag]["tuned"]["tau2"]))
    with VC.Run(f"[{name}] France taus: syn-tuned {syn} (synthetic val of {tag}) vs pooled {pooled} (real val) on the "
                f"test France scores, two-tau + one-owner; rule: syn-tuned unless < 1,000 pairs differ") as r:
        sc = pl.read_parquet(VC.V2 / f"pred_test_France_{name}.parquet", columns=K + ["p"])
        ps, pp = two_tau_one_owner(sc, *syn), two_tau_one_owner(sc, *pooled)
        diff = ps.join(pp, on=K, how="anti").height + pp.join(ps, on=K, how="anti").height
        choice = "syn" if diff >= 1000 else "pooled"
        tau = syn if choice == "syn" else pooled
        out = dict(syn_tuned=syn, pooled=pooled, pairs_syn=ps.height, pairs_pooled=pp.height, pairs_differ=diff,
                   choice=choice, tau1=tau[0], tau2=tau[1],
                   syn_val_f=dict(tuned=ev["syn_val"][tag]["tuned"]["f"], pooled=ev["syn_val"][tag]["pooled_rule"]["f"]))
        (VC.V2 / f"taus_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        VC.res_set(["taus", name], out)
        r.nums.update(**{k: v for k, v in out.items() if k != "syn_val_f"})
        r.outs.append(VC.rel(VC.V2 / f"taus_{name}.json"))
        print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--name", default="v2")
    ap.add_argument("--tags", default="FR_v2")
    ap.add_argument("--tag", default="FR_v2")
    ap.add_argument("--compare", default="")
    a = ap.parse_args(argv)
    tags = a.tags.split(",")
    if a.stage == "train":
        stage_train(tags, a.name)
    elif a.stage == "eval":
        stage_eval(a.name, tags, [c for c in a.compare.split(",") if c])
    elif a.stage == "score":
        stage_score(a.name)
    elif a.stage == "taus":
        stage_taus(a.name, a.tag)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
