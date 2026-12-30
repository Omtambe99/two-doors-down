"""France v5, step 2: stage 2 of v4 retrained with the 5 rc features; synthetic-France val (and real val, report only);
test France scores; France taus by v4's rule; the gate.

  python -m src.france.v5_train train    --name v5 [--real-thin 0] [--fr-thin 0] [--seed 0] [--ce5]
  python -m src.france.v5_train eval     --name v5 [--fracs 0,0.3,0.5]     # FR_v2 / FR_b1 val (+ real val)
  python -m src.france.v5_train score    --name v5                         # test France
  python -m src.france.v5_train taus     --name v5 [--frac 0]              # v4's rule
  python -m src.france.v5_train gate     --name v5 [--frac 0]              # deployed taus: v5 vs v4 on FR_v2 / FR_b1

train: v4's stage 1 unchanged; stage 2 = v4's recipe (v4_train.train_s2_lowmem: lr 0.04, early stop on 10% held-out
  training queries (seed), refit 1.1x, max 4000 rounds; 12 threads) on v4's 7,207,179 stage-2 training rows
  (model_v4/s2_train.parquet, read only) + RC_FEATS from data_cache/fr/v5/rc_train_s<seed>_r<R>_f<F>.parquet (row order
  = s2_keys.parquet = v4's s2_train, checked by v5_rc s2keys).  Model: data_cache/fr/v5/model_<name>/s2_model.txt.
eval: synthetic val fold-0 rows of FR_v2 / FR_b1 (v4 stage 1 -> stage-2 rows -> + rc features at each eval thinning ->
  v5 stage 2); v4's own stage 2 on the same rows must reproduce v4's saved synthetic-val scores exactly.  Reports tuned
  two-tau, at v4's deployed taus, and a one-owner version (a val pair survives iff its p is the max over the val
  predictions + the training-role claimants' two-tau claims on the same record, thinned like the pool).  Real val fold 0
  (report only): full_eval (two-tau per country, pooled rule) at 0% thinning.
score: test France (v4_train.stage_score's code path; rc from all test France S1); v4's stage 2 on the recomputed rows
  must reproduce pred_test_France_v4 exactly.
taus: v4's rule = syn-tuned on FR_v2 val unless the test France pairs differ from the pooled (real val) rule by < 1,000.
gate: synthetic-France val F at the deployed taus, v5 vs v4 (v4 at 0.40/0.71: 0.98590 / 0.98609): >= +0.0005 on BOTH.
"""
from __future__ import annotations

from src.france import v5_common as C  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.france import v2_train as V2T  # noqa: E402
from src.v1 import rc_features as RCF  # noqa: E402

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

C.repoint()
K = C.K
RC_FEATS = RCF.RC_FEATS
V5 = C.V5
P_FLOOR = 0.001
FR_TAG = {"FR_v2": "FR_v2_val", "FR_b1": "FR_b1_all"}


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(y), np.asarray(s)))


def load_m2(name: str):
    import lightgbm as lgb
    m = lgb.Booster(model_file=str(C.mdir(name) / "s2_model.txt"))
    return m, m.feature_name()


CE5 = ["ce5", "ce5_gap_q"]
CE5_FILES = {"real": C.CACHE / "cexl" / "ce_extra_ce5.parquet", "FR_v2": C.CACHE / "cexl" / "ce5_syn_FR_v2.parquet",
             "FR_b1": C.CACHE / "cexl" / "ce5_syn_FR_b1.parquet",
             "test_France": C.CACHE / "cexl" / "ce5_test_France.parquet"}


def attach_ce5(df: pl.DataFrame, source: str) -> pl.DataFrame:
    """df + ce5, ce5_gap_q (multilingual-e5-large cross-encoder; the same other-group / mean rule as cexl)."""
    x = df.drop([c for c in CE5 if c in df.columns]).join(pl.read_parquet(CE5_FILES[source], columns=K + CE5), on=K,
                                                          how="left", maintain_order="left")
    assert x.height == df.height and x["ce5"].null_count() == 0, f"{source}: rows without ce5"
    return x


def meta(name: str) -> dict:
    p = C.mdir(name) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------------------------------------------------------------
def stage_train(name: str, real_thin: float, fr_thin: float, seed: int, ce5: bool = False):
    import lightgbm as lgb
    import src.baseline_v1 as V
    from src.v1 import run_stage2 as RS
    from src.france import v5_rc as R
    md = C.mdir(name)
    if (md / "s2_model.txt").exists():
        C.say(f"{name}: stage 2 exists")
        return
    _, _, _, L3 = C.load_v4_models()
    feats = L3 + RC_FEATS + (CE5 if ce5 else [])
    rcp = R.train_rc_path(seed, real_thin, fr_thin)
    with C.Run(f"[{name}] stage-2 train: v4's recipe (lr 0.04, early stop on 10% held-out training queries seed {seed}, "
               f"refit 1.1x, max 4000 rounds, {C.N_THREADS} threads) on v4's s2_train rows + {len(RC_FEATS)} rc features "
               f"(real pool thinned {real_thin:.0%}, FR_v2 pool thinned {fr_thin:.0%}; {len(feats)} features)") as r:
        tr = pl.read_parquet(C.M4 / "s2_train.parquet", columns=list(dict.fromkeys(["s1_id", "y", "tag"] + L3)))
        keys = pl.read_parquet(V5 / "s2_keys.parquet", columns=["s1_id", "y"])
        assert keys["s1_id"].equals(tr["s1_id"]) and keys["y"].equals(tr["y"]), "s2_keys order != v4 s2_train"
        rc = pl.read_parquet(rcp)
        assert rc["s1_id"].equals(tr["s1_id"])
        tr = tr.hstack(rc.select(RC_FEATS))
        if ce5:
            kk = pl.read_parquet(V5 / "s2_keys.parquet", columns=[*K, "universe"])
            parts = [attach_ce5(kk.filter(pl.col("universe") == U).select(K), "real" if U in C.REAL_U else U)
                     for U in list(C.REAL_U) + ["FR_v2"]]
            c5 = pl.concat(parts)
            assert c5.select(K).equals(kk.select(K))
            tr = tr.hstack(c5.select(CE5))
            del kk, parts, c5
        del rc, keys
        gc.collect()
        params = dict(RS.LGB_PARAMS, seed=seed, learning_rate=0.04, num_threads=C.N_THREADS)
        hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.10, seed=seed)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        X = V.to_matrix(tr, feats)
        y = tr["y"].to_numpy()
        tags = tr["tag"].to_numpy()
        del tr, hold
        gc.collect()
        t1 = time.time()
        da = lgb.Dataset(X[~ho], y[~ho], feature_name=feats, free_raw_data=True)
        dh = lgb.Dataset(X[ho], y[ho], reference=da, feature_name=feats, free_raw_data=True)
        m = lgb.train(params, da, 4000, valid_sets=[dh],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        best = m.best_iteration
        hl = float(m.best_score["valid_0"]["binary_logloss"])
        # held-out log-loss of the France-synthetic rows alone (diagnostic)
        pho = m.predict(X[ho], num_iteration=best, num_threads=C.N_THREADS)
        fr_ho = tags[ho] == "FR_v2"
        eps = 1e-15
        ll = lambda yy, pp: float(-np.mean(yy * np.log(np.clip(pp, eps, 1)) + (1 - yy) * np.log(np.clip(1 - pp, eps, 1))))  # noqa: E731
        r.nums.update(best_iter=best, holdout_logloss=hl, holdout_logloss_FR_v2=ll(y[ho][fr_ho], pho[fr_ho]),
                      holdout_logloss_real=ll(y[ho][~fr_ho], pho[~fr_ho]))
        del da, dh, m, pho
        gc.collect()
        dall = lgb.Dataset(X, y, feature_name=feats)
        m2 = lgb.train(params, dall, int(best * 1.1))
        tmp = md / "s2_model.txt.tmp"
        m2.save_model(str(tmp))
        import os
        os.replace(tmp, md / "s2_model.txt")
        imp = pl.DataFrame({"feature": feats, "gain": m2.feature_importance("gain")}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        imp.write_csv(md / "importance_s2.csv")
        names = imp["feature"].to_list()
        for f in RC_FEATS + ["cexl", "p"] + (CE5 if ce5 else []):
            r.nums[f"share_{f}"] = float(imp.filter(pl.col("feature") == f)["share"][0])
            r.nums[f"rank_{f}"] = names.index(f) + 1
        r.nums.update(rows=X.shape[0], trees=m2.num_trees(), train_s=round(time.time() - t1))
        (md / "meta.json").write_text(json.dumps(dict(real_thin=real_thin, fr_thin=fr_thin, seed=seed, ce5=ce5,
                                                      rc_file=C.rel(rcp), feats=feats, **r.nums), indent=1, default=float))
        r.outs.append(C.rel(md / "s2_model.txt"))
        C.res_set(["train", name], dict(real_thin=real_thin, fr_thin=fr_thin, seed=seed, ce5=ce5, **r.nums))


# ---------------------------------------------------------------------------------------------------------------------
def score_rows_rc(m1, L2, x: pl.DataFrame, recs: pl.DataFrame, models: dict, rc: pl.DataFrame | None) -> pl.DataFrame:
    """= v2_train.score_rows for several stage-2 models at once: models = {label: (booster, feature list)}; stage-2 rows
    get the rc features (joined by (s1_id, rec_id)) when rc is given.  -> K, [y], p1, p2_<label>..."""
    import src.baseline_v1 as V
    from src.v1 import stage2 as S2
    x = x.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(x, L2)), dtype=pl.Float64))
    f2 = S2.s2_features(V.s2_input(x.filter(pl.col("p") >= V.P_FLOOR)), recs)
    if rc is not None:
        f2 = f2.join(rc.select(*K, *RC_FEATS), on=K, how="left", maintain_order="left")
        assert f2["rc_max_oth"].null_count() == 0, "stage-2 rows without rc features"
    p2 = {f"p2_{k}": pl.Series(V.predict_np(m, V.to_matrix(f2, fl))) for k, (m, fl) in models.items()}
    f2 = f2.select(*K, **p2)
    keep = [c for c in ("y",) if c in x.columns]
    return x.select(*K, *keep, p1="p").join(f2, on=K, how="left", maintain_order="left")


def final(sc: pl.DataFrame, label: str) -> pl.DataFrame:
    c = f"p2_{label}"
    keep = [k for k in ("y",) if k in sc.columns]
    return sc.select(*K, *keep, p=pl.when(pl.col(c).is_not_null()).then(pl.col(c)).otherwise(pl.col("p1") * 1e-3))


def claims_syn(tag: str, frac: float, taus: tuple) -> pl.DataFrame:
    """Two-tau claims (universe, rec_id, p) of the training-role S1 of a synthetic universe (stage-1 p: FR_v2 = v4 OOF,
    FR_b1 = v4 full model), thinned like the val pool (eval hash seed)."""
    import src.baseline_v0 as B0
    from src.france import v5_rc as R
    if tag == "FR_v2":
        o = R.oof_pool("FR_v2")
    else:
        a = pl.read_parquet(R.p1_path("FR_b1_all"), columns=[*K, "universe", "fold", "p"])
        o = a.filter(pl.col("fold") >= 1).select("universe", *K, "p")
    o = R._thin(o, frac, C.EVAL_SEED)
    pr = B0.apply_policy(o.select(*K, "p"), *taus).join(o.select(*K, "p"), on=K, how="left")
    return pr.select(universe=pl.lit(tag), rec_id="rec_id", p="p")


def syn_eval_one(sc: pl.DataFrame, es: pl.DataFrame, ts: pl.DataFrame, taus: tuple, claims: pl.DataFrame | None) -> float:
    import src.baseline_v0 as B0
    from src.scorer import per_entity_f05
    pred = B0.apply_policy(sc.select(*K, "p"), *taus).join(sc.select(*K, "p"), on=K, how="left")
    if claims is not None:
        pred = RCF.one_owner(pred.with_columns(universe=pl.lit(claims["universe"][0] if claims.height else "x")),
                             claims)
    return float(per_entity_f05(pred.select(K), ts, es.select("s1_id"))["f"].mean())


def stage_eval(name: str, fracs: list[float], real: bool = True):
    import src.baseline_v1 as V
    from src.france import v5_rc as R
    m1, m2v4, L2, L3v4 = C.load_v4_models()
    m2, L3 = load_m2(name)
    models = {"v4": (m2v4, L3v4), name: (m2, L3)}
    out = C.res_get(["eval", name], {}) or {}
    with C.Run(f"[{name}] synthetic-France val (fold-0 queries of FR_v2 / FR_b1): v4 stage 1 -> stage-2 rows + rc "
               f"features at thinning {fracs}; v4's stage 2 on the same rows reproduces its saved scores; tuned two-tau, "
               f"at v4's deployed taus {C.V4_TAUS}, one-owner version") as r:
        for tag in ("FR_v2", "FR_b1"):
            es = C.SP.syn_ents(tag, "val")
            ts = pl.read_parquet(C.syn_dir(tag) / "truth.parquet").join(es.select("s1_id"), on="s1_id", how="semi")
            cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
            x = pl.scan_parquet(C.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(
                K + ["y"] + cols).collect()
            x = C.C4.attach_cx(VF.attach(x, tag), C.C4.cx_table(tag))
            if "ce5" in L3:
                x = attach_ce5(x, tag)
            recs = C.SP.load_syn_recs(tag, x["rec_id"])
            v4s = pl.read_parquet(C.M4 / f"synval_scores_{tag}.parquet", columns=[*K, "p"])
            o = out.get(tag, {})
            for frac in fracs:
                t = C.ftag(frac)
                rc = pl.read_parquet(V5 / f"rc_val_{tag}_{t}.parquet")
                sc = score_rows_rc(m1, L2, x, recs, models, rc)
                # v4 reproduction (its stage 2 ignores rc)
                a4 = final(sc, "v4").join(v4s, on=K, how="full", coalesce=True, suffix="_saved")
                rep = float((a4["p"] - a4["p_saved"]).abs().max())
                assert rep == 0.0 and a4["p"].null_count() == 0 and a4["p_saved"].null_count() == 0, (tag, rep)
                s5 = final(sc, name)
                s5.write_parquet(C.mdir(name) / f"synval_scores_{tag}_{t}.parquet")
                s4 = final(sc, "v4")
                tuned = C.SP.tune_country(s5.select(*K, "y", "p"), es, ts)
                dep5 = C.SP.tune_country(s5.select(*K, "y", "p"), es, ts, C.V4_TAUS)["f"]
                dep4 = C.SP.tune_country(s4.select(*K, "y", "p"), es, ts, C.V4_TAUS)["f"]
                cl = claims_syn(tag, frac, C.V4_TAUS)
                oo5 = syn_eval_one(s5, es, ts, C.V4_TAUS, cl)
                oo4 = syn_eval_one(s4, es, ts, C.V4_TAUS, cl)
                chk = syn_eval_one(s4, es, ts, C.V4_TAUS, None)
                assert abs(chk - dep4) < 1e-12, (chk, dep4)
                o[t] = dict(tuned=tuned, at_v4_taus=dep5, v4_at_v4_taus=dep4, d_at_v4_taus=dep5 - dep4,
                            oo_at_v4_taus=oo5, v4_oo_at_v4_taus=oo4, d_oo=oo5 - oo4, auc=_auc(s5["y"], s5["p"]),
                            auc_v4=_auc(s4["y"], s4["p"]), v4_repro_maxabs=rep)
                r.nums.update({f"{tag}_{t}_tuned": tuned["f"], f"{tag}_{t}_tau": f"{tuned['tau1']}/{tuned['tau2']}",
                               f"{tag}_{t}_d_v4taus": dep5 - dep4, f"{tag}_{t}_d_oo": oo5 - oo4,
                               f"{tag}_{t}_v4": dep4})
                C.say(tag, t, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in o[t].items() if k != "tuned"},
                      "tuned", tuned)
                del sc, s5, s4, rc
                gc.collect()
            out[tag] = o
            del x, recs
            gc.collect()
        C.res_set(["eval", name], out)
    if real:
        with C.Run(f"[{name}] REAL val fold 0 (report only; t03 kept rows; cexl = mean of A and B; rc at 0% thinning): "
                   f"two-tau per country + pooled rule (v4's real-val eval) for v5 and v4 on the same rows") as r:
            import src.baseline_v11 as V11
            from src.split import truth_pairs
            from src.v1 import run_stage2 as RS
            e = V.val_ents()
            truth = truth_pairs(e.select("s1_id"))
            vp = pl.read_parquet(R.p1_path("realval"), columns=[*K, "y", "universe", "country", "sub", "p"])
            k = vp.filter(pl.col("p") >= P_FLOOR)
            x = V11._rows_for(k, V.L2_FEATS + V.T1Q_SRC)
            keys = VF.name_keys("train")
            x = C.C4.attach_cx(VF.attach(x, "train", keys), C.C4.cx_table("real"))
            if "ce5" in L3:
                x = attach_ce5(x, "real")
            del keys
            recs = V.load_recs("train", x["rec_id"])
            rc = pl.read_parquet(V5 / "rc_val_real_t00.parquet")
            sc = score_rows_rc(m1, L2, x.drop("p"), recs, models, rc)
            del x, recs
            gc.collect()
            assert float((sc["p1"] - sc.join(k.select(*K, pk="p"), on=K, how="left")["pk"]).abs().max()) == 0.0
            res = {}
            for lab in ("v4", name):
                s2 = sc.select(*K, "y", "p1", p2=f"p2_{lab}").drop_nulls("p2")
                pairs = V.l3_scores(vp.select(*K, "y", "p"), s2).join(e.select("s1_id"), on="s1_id", how="semi")
                o = RS.full_eval(pairs, lab, truth, e, detail=False)
                res[lab] = {kk: o[kk] for kk in ("mix", "US", "India", "US_A", "US_B", "tau_US", "tau_India", "pooled")}
                if lab == "v4":
                    r.nums["v4_repro_absdiff"] = abs(o["mix"] - C.v4_res(["eval", "v4", "real_val", "mix"]))
                    assert r.nums["v4_repro_absdiff"] < 1e-9, r.nums
                r.nums.update({f"{lab}_mix": o["mix"], f"{lab}_US": o["US"], f"{lab}_India": o["India"],
                               f"{lab}_pooled": f"{o['pooled']['tau1']}/{o['pooled']['tau2']}"})
            res["d_mix"] = res[name]["mix"] - res["v4"]["mix"]
            r.nums["d_mix"] = res["d_mix"]
            C.res_set(["eval_real", name], res)


# ---------------------------------------------------------------------------------------------------------------------
def stage_score(name: str):
    from src.france import ovh_b_test as BTst
    C.repoint()
    m1, m2v4, L2, L3v4 = C.load_v4_models()
    m2, L3 = load_m2(name)
    models = {"v4": (m2v4, L3v4), name: (m2, L3)}
    with C.Run(f"[{name}] test France scores: v4's score path (cached v1.1 kept pairs + sub1_sim + cexl_test_France; "
               f"v4 stage 1) + rc features from ALL test France S1 (v4 p1) + v5 stage 2; v4's stage 2 on the same rows "
               f"must reproduce pred_test_France_v4") as r:
        rows = VF.attach(pl.read_parquet(BTst.ROWS), "test")
        rows = C.C4.attach_cx(rows, C.C4.cx_table("test_France"))
        if "ce5" in L3:
            rows = attach_ce5(rows, "test_France")
        recs = BTst.france_recs()
        rc = pl.read_parquet(V5 / "rc_test_France.parquet")
        outs = []
        for cc in V2T._query_chunks(rows, 60_000):
            sc = score_rows_rc(m1, L2, cc, recs, models, rc)
            outs.append(cc.select(*K, "pp", "rk_pp").join(sc, on=K, how="left", maintain_order="left"))
        o = pl.concat(outs)
        ref = pl.read_parquet(C.V4 / "pred_test_France_v4.parquet")
        j = ref.join(o, on=K, how="full", coalesce=True)
        assert j["p1_right"].null_count() == 0 if "p1_right" in j.columns else True
        assert o.height == ref.height and j.height == ref.height, "row set differs from v4's France file"
        r.nums["p1_maxabs_vs_v4"] = float((j["p1"] - j["p1_right"]).abs().max())
        r.nums["p2_v4_maxabs_vs_v4"] = float((j["p2"] - j["p2_v4"]).abs().max())
        r.nums["p2_null_mismatch"] = int((j["p2"].is_null() != j["p2_v4"].is_null()).sum())
        assert r.nums["p1_maxabs_vs_v4"] == 0 and r.nums["p2_v4_maxabs_vs_v4"] == 0 and r.nums["p2_null_mismatch"] == 0
        out = o.select(*K, "pp", "rk_pp", "p1", p2=f"p2_{name}").with_columns(
            p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3))
        path = V5 / f"pred_test_France_{name}.parquet"
        out.write_parquet(path, compression="zstd")
        jj = out.join(ref.select(*K, p_v4="p"), on=K)
        r.nums.update(pairs=out.height, rescored=int(out["p2"].is_not_null().sum()),
                      mean_abs_dp_vs_v4=float((jj["p"] - jj["p_v4"]).abs().mean()),
                      share_dp_gt_0_1=float(((jj["p"] - jj["p_v4"]).abs() > 0.1).mean()))
        r.outs.append(C.rel(path))


def stage_taus(name: str, frac: float):
    t = C.ftag(frac)
    ev = C.res_get(["eval", name])
    er = C.res_get(["eval_real", name, name])
    pooled = (float(er["pooled"]["tau1"]), float(er["pooled"]["tau2"]))
    syn = (float(ev["FR_v2"][t]["tuned"]["tau1"]), float(ev["FR_v2"][t]["tuned"]["tau2"]))
    with C.Run(f"[{name}] France taus (v4's rule): syn-tuned {syn} (FR_v2 val at {t}) vs pooled {pooled} (real val) on "
               f"the test France scores, two-tau + one-owner; syn-tuned unless < 1,000 pairs differ") as r:
        sc = pl.read_parquet(V5 / f"pred_test_France_{name}.parquet", columns=K + ["p"])
        ps, pp = V2T.two_tau_one_owner(sc, *syn), V2T.two_tau_one_owner(sc, *pooled)
        diff = ps.join(pp, on=K, how="anti").height + pp.join(ps, on=K, how="anti").height
        choice = "syn" if diff >= 1000 else "pooled"
        tau = syn if choice == "syn" else pooled
        out = dict(syn_tuned=syn, pooled=pooled, pairs_syn=ps.height, pairs_pooled=pp.height, pairs_differ=diff,
                   choice=choice, tau1=tau[0], tau2=tau[1], eval_frac=frac)
        (V5 / f"taus_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        C.res_set(["taus", name], out)
        r.nums.update(**out)
        r.outs.append(C.rel(V5 / f"taus_{name}.json"))
        print(json.dumps(out, indent=1))


def stage_gate(name: str, fracs: list[float]):
    taus = json.loads((V5 / f"taus_{name}.json").read_text(encoding="utf-8"))
    tau = (taus["tau1"], taus["tau2"])
    with C.Run(f"[{name}] GATE: synthetic-France val at the deployed taus {tau} (v4's rule) vs v4 at 0.40/0.71 "
               f"(0.98590 / 0.98609), exact scorer; >= +0.0005 on BOTH FR_v2 and FR_b1; also one-owner and thinning "
               f"{fracs}") as r:
        out = {"taus": list(tau), "v4_ref": C.V4_REF}
        for tag in ("FR_v2", "FR_b1"):
            es = C.SP.syn_ents(tag, "val")
            ts = pl.read_parquet(C.syn_dir(tag) / "truth.parquet").join(es.select("s1_id"), on="s1_id", how="semi")
            v4s = pl.read_parquet(C.M4 / f"synval_scores_{tag}.parquet", columns=[*K, "y", "p"])
            f4 = C.SP.tune_country(v4s, es, ts, C.V4_TAUS)["f"]
            assert abs(f4 - C.V4_REF[tag]) < 5e-6, (tag, f4)
            for frac in fracs:
                t = C.ftag(frac)
                s5 = pl.read_parquet(C.mdir(name) / f"synval_scores_{tag}_{t}.parquet")
                f5 = C.SP.tune_country(s5.select(*K, "y", "p"), es, ts, tau)["f"]
                cl4 = claims_syn(tag, frac, C.V4_TAUS)
                cl5 = claims_syn(tag, frac, tau)
                oo5 = syn_eval_one(s5, es, ts, tau, cl5)
                oo4 = syn_eval_one(v4s, es, ts, C.V4_TAUS, cl4)
                out[f"{tag}_{t}"] = dict(v5=f5, v4=f4, d=f5 - f4, v5_oo=oo5, v4_oo=oo4, d_oo=oo5 - oo4)
                r.nums.update({f"{tag}_{t}_v5": f5, f"{tag}_{t}_d": f5 - f4, f"{tag}_{t}_d_oo": oo5 - oo4})
        t0 = C.ftag(fracs[0])
        g = {tag: out[f"{tag}_{t0}"]["d"] >= 0.0005 for tag in ("FR_v2", "FR_b1")}
        out["gate_primary_frac"] = fracs[0]
        out["gate"] = g
        out["gate_passed"] = all(g.values())
        out["oo_both_positive"] = all(out[f"{tag}_{t0}"]["d_oo"] > 0 for tag in ("FR_v2", "FR_b1"))
        r.nums.update(gate_passed=out["gate_passed"], oo_both_positive=out["oo_both_positive"])
        C.res_set(["gate", name], out)
        print(json.dumps(out, indent=1, default=float))


def stage_heldout(name: str, frac: float):
    """Held-out halves on the synthetic val: S1 split by hash(s1_id, 5) % 2; two-tau tuned on one half (v5 and v4 each
    tuned on their own scores), applied to the other; both directions; exact scorer; with and without one-owner."""
    t = C.ftag(frac)
    with C.Run(f"[{name}] held-out halves (synthetic val at {t}): taus tuned on one half, applied to the other, v5 vs "
               f"v4, both directions") as r:
        out = {}
        for tag in ("FR_v2", "FR_b1"):
            es = C.SP.syn_ents(tag, "val").with_columns(h=(pl.col("s1_id").hash(5) % 2).cast(pl.Int8))
            ts = pl.read_parquet(C.syn_dir(tag) / "truth.parquet").join(es.select("s1_id"), on="s1_id", how="semi")
            sc = {"v5": pl.read_parquet(C.mdir(name) / f"synval_scores_{tag}_{t}.parquet").select(*K, "y", "p"),
                  "v4": pl.read_parquet(C.M4 / f"synval_scores_{tag}.parquet", columns=[*K, "y", "p"])}
            o = {}
            for a_, b_ in ((0, 1), (1, 0)):
                ea, eb = es.filter(pl.col("h") == a_), es.filter(pl.col("h") == b_)
                res = {}
                for lab, s in sc.items():
                    sa = s.join(ea.select("s1_id"), on="s1_id", how="semi")
                    sb = s.join(eb.select("s1_id"), on="s1_id", how="semi")
                    tu = C.SP.tune_country(sa, ea, ts.join(ea.select("s1_id"), on="s1_id", how="semi"))
                    tau = (tu["tau1"], tu["tau2"])
                    tb = ts.join(eb.select("s1_id"), on="s1_id", how="semi")
                    f = C.SP.tune_country(sb, eb, tb, tau)["f"]
                    cl = claims_syn(tag, frac, tau)
                    foo = syn_eval_one(sb, eb, tb, tau, cl)
                    res[lab] = dict(tau=list(tau), f=f, f_oo=foo)
                o[f"{a_}to{b_}"] = dict(res, d=res["v5"]["f"] - res["v4"]["f"], d_oo=res["v5"]["f_oo"] - res["v4"]["f_oo"])
                r.nums[f"{tag}_{a_}to{b_}_d"] = o[f"{a_}to{b_}"]["d"]
                r.nums[f"{tag}_{a_}to{b_}_d_oo"] = o[f"{a_}to{b_}"]["d_oo"]
            out[tag] = o
        C.res_set(["heldout", name, t], out)
        print(json.dumps(out, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--name", default="v5")
    ap.add_argument("--real-thin", type=float, default=0.0)
    ap.add_argument("--fr-thin", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fracs", default="0,0.3,0.5")
    ap.add_argument("--frac", type=float, default=0.0)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--ce5", action="store_true", help="train: + ce5, ce5_gap_q as stage-2 features")
    a = ap.parse_args(argv)
    fracs = [float(x) for x in a.fracs.split(",")]
    if a.stage == "train":
        stage_train(a.name, a.real_thin, a.fr_thin, a.seed, a.ce5)
    elif a.stage == "eval":
        stage_eval(a.name, fracs, real=not a.no_real)
    elif a.stage == "score":
        stage_score(a.name)
    elif a.stage == "taus":
        stage_taus(a.name, a.frac)
    elif a.stage == "gate":
        stage_gate(a.name, fracs)
    elif a.stage == "heldout":
        stage_heldout(a.name, a.frac)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
