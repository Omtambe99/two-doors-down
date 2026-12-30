"""France v6, step 3: stage 2 (v5's recipe = v4's recipe + the 5 rc features) on the enlarged rows; synthetic-France
val (+ real val, report only); test France scores; France taus (v5's rule); the gate vs v5; held-out halves; the
HELD-OUT PSEUDO-FOLD check; the 3-seed bag rider.

  python -m src.france.v6_train train    --name v6 [--seed 0] [--real-thin 0.3] [--fr-thin 0]
  python -m src.france.v6_train eval     --name v6 [--fracs 0,0.3,0.5] [--no-real]
  python -m src.france.v6_train score    --name v6 [--oofpool]        # test France (+ diagnostic: rc from the OOF-like pool)
  python -m src.france.v6_train taus     --name v6 [--frac 0]         # v5's rule (syn-tuned unless < 1,000 pairs differ)
  python -m src.france.v6_train gate     --name v6 [--fracs 0,0.3,0.5]  # deployed taus: v6 vs v5 (0.56/0.73) on FR_v2 / FR_b1
  python -m src.france.v6_train heldout  --name v6 [--frac 0]
  python -m src.france.v6_train pseudo   --name v6                    # held-out pseudo-fold (France fold 0, never trained on)
  python -m src.france.v6_train bag      --names v6,v6s1,v6s2 --out v6bag   # mean of the stage-2 seeds (val + test)

GATE: synthetic-France val at the deployed taus >= v5 - 0.0002 on BOTH FR_v2 and FR_b1 (v5 at 0.56/0.73 = 0.98743 /
0.98783, recomputed from data_cache/fr/v5/model_v5r30/synval_scores_*_t00.parquet), AND on the held-out pseudo-fold
>= 98% of v5's confident labels keep their decision under v6's file rule.
"""
from __future__ import annotations

from src.france import v6_common as C  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.france import v2_train as V2T  # noqa: E402
from src.france import v2_variant as V2V  # noqa: E402
from src.france import ovh_b_test as BTst  # noqa: E402
from src.france import v6_rc as R  # noqa: E402
from src.v1 import rc_features as RCF  # noqa: E402

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

C.repoint()
K = C.K
RC_FEATS = RCF.RC_FEATS
V6 = C.V6
P_FLOOR = C.P_FLOOR
V5_RES = C.ROOT / "eda_outputs" / "12_france_v5_results.json"


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(y), np.asarray(s)))


def meta(name: str) -> dict:
    p = C.mdir(name) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def v5_res(path: list[str], default=None):
    r = json.loads(V5_RES.read_text(encoding="utf-8"))
    for k in path:
        if not isinstance(r, dict) or k not in r:
            return default
        r = r[k]
    return r


# ---------------------------------------------------------------------------------------------------------------------
def stage_train(name: str, seed: int, real_thin: float, fr_thin: float):
    import lightgbm as lgb
    import src.baseline_v1 as V
    from src.v1 import run_stage2 as RS
    md = C.mdir(name)
    if (md / "s2_model.txt").exists():
        C.say(f"{name}: stage 2 exists")
        return
    _, L3, _ = C.C4.feats()
    feats = L3 + RC_FEATS
    rcp = R.train_rc_path(seed, real_thin, fr_thin)
    with C.Run(f"[{name}] stage-2 train: v5's recipe (lr 0.04, early stop on 10% held-out training queries seed {seed}, "
               f"refit 1.1x, max 4000 rounds, {C.N_THREADS} threads) on v6's s2_train rows (real + FR_v2 + FR_test pseudo) "
               f"+ {len(RC_FEATS)} rc features ({len(feats)} features)") as r:
        tr = pl.read_parquet(C.S1D / "s2_train.parquet", columns=list(dict.fromkeys(["s1_id", "y", "tag"] + L3)))
        keys = pl.read_parquet(C.S1D / "s2_keys.parquet", columns=["s1_id", "y"])
        assert keys["s1_id"].equals(tr["s1_id"]) and keys["y"].equals(tr["y"]), "s2_keys order != s2_train"
        rc = pl.read_parquet(rcp)
        assert rc["s1_id"].equals(tr["s1_id"])
        tr = tr.hstack(rc.select(RC_FEATS))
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
        pho = m.predict(X[ho], num_iteration=best, num_threads=C.N_THREADS)
        eps = 1e-15
        ll = lambda yy, pp: float(-np.mean(yy * np.log(np.clip(pp, eps, 1)) + (1 - yy) * np.log(np.clip(1 - pp, eps, 1))))  # noqa: E731
        r.nums.update(best_iter=best, holdout_logloss=hl)
        for tg in np.unique(tags[ho]):
            sel = tags[ho] == tg
            r.nums[f"holdout_logloss_{tg}"] = ll(y[ho][sel], pho[sel])
        del da, dh, m, pho
        gc.collect()
        dall = lgb.Dataset(X, y, feature_name=feats)
        m2 = lgb.train(params, dall, int(best * 1.1))
        tmp = md / "s2_model.txt.tmp"
        m2.save_model(str(tmp))
        os.replace(tmp, md / "s2_model.txt")
        imp = pl.DataFrame({"feature": feats, "gain": m2.feature_importance("gain")}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        imp.write_csv(md / "importance_s2.csv")
        names = imp["feature"].to_list()
        for f in RC_FEATS + ["cexl", "p"]:
            r.nums[f"share_{f}"] = float(imp.filter(pl.col("feature") == f)["share"][0])
            r.nums[f"rank_{f}"] = names.index(f) + 1
        r.nums.update(rows=X.shape[0], trees=m2.num_trees(), train_s=round(time.time() - t1))
        (md / "meta.json").write_text(json.dumps(dict(real_thin=real_thin, fr_thin=fr_thin, seed=seed,
                                                      rc_file=C.rel(rcp), feats=feats, **r.nums), indent=1, default=float))
        r.outs.append(C.rel(md / "s2_model.txt"))
        C.res_set(["train", name], dict(real_thin=real_thin, fr_thin=fr_thin, seed=seed, **r.nums))


# ---------------------------------------------------------------------------------------------------------------------
def score_rows_rc(m1, L2, x: pl.DataFrame, recs: pl.DataFrame, models: dict, rc: pl.DataFrame | None) -> pl.DataFrame:
    """= v5_train.score_rows_rc: stage 1 -> stage-2 rows (+ rc joined by key) -> p2 per model. -> K, [y], p1, p2_<label>"""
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


def claims_syn(tag: str, frac: float, taus: tuple, src: str = "v6") -> pl.DataFrame:
    """Two-tau claims (universe, rec_id, p) of the training-role S1 of a synthetic universe from stage-1 p (FR_v2 = OOF,
    FR_b1 = full model), thinned like the val pool (eval hash seed).  src 'v6' = v6's stage 1, 'v5' = v4's (v5's gate)."""
    import src.baseline_v0 as B0
    if src == "v6":
        if tag == "FR_v2":
            o = R.oof_pool("FR_v2")
        else:
            a = pl.read_parquet(R.p1_path("FR_b1_all"), columns=[*K, "universe", "fold", "p"])
            o = a.filter(pl.col("fold") >= 1).select("universe", *K, "p")
    else:
        if tag == "FR_v2":
            o = pl.read_parquet(C.M4 / "oof.parquet", columns=[*K, "universe", "p"]).filter(
                pl.col("universe") == "FR_v2").select("universe", *K, pl.col("p").cast(pl.Float64))
        else:
            a = pl.read_parquet(C.V5 / "p1_FR_b1_all.parquet", columns=[*K, "universe", "fold", "p"])
            o = a.filter(pl.col("fold") >= 1).select("universe", *K, "p")
    o = R._thin(o, frac, C.EVAL_SEED)
    pr = B0.apply_policy(o.select(*K, "p"), *taus).join(o.select(*K, "p"), on=K, how="left")
    return pr.select(universe=pl.lit(tag), rec_id="rec_id", p="p")


def syn_eval_one(sc: pl.DataFrame, es: pl.DataFrame, ts: pl.DataFrame, taus: tuple, claims: pl.DataFrame | None) -> float:
    import src.baseline_v0 as B0
    from src.scorer import per_entity_f05
    pred = B0.apply_policy(sc.select(*K, "p"), *taus).join(sc.select(*K, "p"), on=K, how="left")
    if claims is not None:
        pred = RCF.one_owner(pred.with_columns(universe=pl.lit(claims["universe"][0] if claims.height else "x")), claims)
    return float(per_entity_f05(pred.select(K), ts, es.select("s1_id"))["f"].mean())


def v5_synval(tag: str, frac: float) -> pl.DataFrame:
    return pl.read_parquet(C.M5 / f"synval_scores_{tag}_{C.ftag(frac)}.parquet", columns=[*K, "y", "p"])


def syn_truth(tag: str):
    es = C.SP.syn_ents(tag, "val")
    ts = pl.read_parquet(C.syn_dir(tag) / "truth.parquet").join(es.select("s1_id"), on="s1_id", how="semi")
    return es, ts


def stage_eval(name: str, fracs: list[float], real: bool = True):
    import src.baseline_v1 as V
    m1, L2 = C.load_s1()
    m2, L3 = C.load_m2(name)
    models = {name: (m2, L3)}
    out = C.res_get(["eval", name], {}) or {}
    with C.Run(f"[{name}] synthetic-France val (fold-0 queries of FR_v2 / FR_b1): v6 stage 1 -> stage-2 rows + rc "
               f"features at thinning {fracs} -> v6 stage 2; tuned two-tau, at v5's taus {C.V5_TAUS} (v5 from its saved "
               f"scores), at v4's taus, one-owner version") as r:
        for tag in ("FR_v2", "FR_b1"):
            es, ts = syn_truth(tag)
            cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
            x = pl.scan_parquet(C.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(
                K + ["y"] + cols).collect()
            x = C.C4.attach_cx(VF.attach(x, tag), C.C4.cx_table(tag))
            recs = C.SP.load_syn_recs(tag, x["rec_id"])
            o = out.get(tag, {})
            for frac in fracs:
                t = C.ftag(frac)
                rc = pl.read_parquet(V6 / f"rc_val_{tag}_{t}.parquet")
                sc = score_rows_rc(m1, L2, x, recs, models, rc)
                p1chk = sc.join(pl.read_parquet(R.p1_path("FR_v2_val" if tag == "FR_v2" else "FR_b1_all"),
                                                columns=[*K, "p"]), on=K, how="left")
                assert float((p1chk["p1"] - p1chk["p"]).abs().max()) == 0.0, "stage-1 p differs from p1 file"
                s6 = final(sc, name)
                s6.write_parquet(C.mdir(name) / f"synval_scores_{tag}_{t}.parquet")
                s5 = v5_synval(tag, frac)
                tuned = C.SP.tune_country(s6.select(*K, "y", "p"), es, ts)
                f6_v5t = C.SP.tune_country(s6.select(*K, "y", "p"), es, ts, C.V5_TAUS)["f"]
                f5_v5t = C.SP.tune_country(s5, es, ts, C.V5_TAUS)["f"]
                f6_v4t = C.SP.tune_country(s6.select(*K, "y", "p"), es, ts, C.V4_TAUS)["f"]
                cl6 = claims_syn(tag, frac, C.V5_TAUS, "v6")
                cl5 = claims_syn(tag, frac, C.V5_TAUS, "v5")
                oo6 = syn_eval_one(s6, es, ts, C.V5_TAUS, cl6)
                oo5 = syn_eval_one(s5, es, ts, C.V5_TAUS, cl5)
                o[t] = dict(tuned=tuned, at_v5_taus=f6_v5t, v5_at_v5_taus=f5_v5t, d_at_v5_taus=f6_v5t - f5_v5t,
                            at_v4_taus=f6_v4t, oo_at_v5_taus=oo6, v5_oo_at_v5_taus=oo5, d_oo=oo6 - oo5,
                            auc=_auc(s6["y"], s6["p"]), auc_v5=_auc(s5["y"], s5["p"]),
                            auc_stage1=_auc(sc["y"], sc["p1"]))
                r.nums.update({f"{tag}_{t}_tuned": tuned["f"], f"{tag}_{t}_tau": f"{tuned['tau1']}/{tuned['tau2']}",
                               f"{tag}_{t}_d_v5taus": f6_v5t - f5_v5t, f"{tag}_{t}_d_oo": oo6 - oo5,
                               f"{tag}_{t}_v5": f5_v5t})
                C.say(tag, t, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in o[t].items() if k != "tuned"},
                      "tuned", tuned)
                del sc, s6, s5, rc
                gc.collect()
            out[tag] = o
            del x, recs
            gc.collect()
        C.res_set(["eval", name], out)
    if real:
        with C.Run(f"[{name}] REAL val fold 0 (report only; t03 kept rows; cexl = mean of A and B; rc at 0% thinning): "
                   f"two-tau per country + pooled rule; v5 = 0.99085 (12_france_v5_results)") as r:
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
            del keys
            recs = V.load_recs("train", x["rec_id"])
            rc = pl.read_parquet(V6 / "rc_val_real_t00.parquet")
            sc = score_rows_rc(m1, L2, x.drop("p"), recs, models, rc)
            del x, recs
            gc.collect()
            assert float((sc["p1"] - sc.join(k.select(*K, pk="p"), on=K, how="left")["pk"]).abs().max()) == 0.0
            s2 = sc.select(*K, "y", "p1", p2=f"p2_{name}").drop_nulls("p2")
            pairs = V.l3_scores(vp.select(*K, "y", "p"), s2).join(e.select("s1_id"), on="s1_id", how="semi")
            o = RS.full_eval(pairs, name, truth, e, detail=False)
            res = {name: {kk: o[kk] for kk in ("mix", "US", "India", "US_A", "US_B", "tau_US", "tau_India", "pooled")}}
            res["v5_mix"] = v5_res(["eval_real", "v5r30", "v5r30", "mix"])
            res["v4_mix"] = v5_res(["eval_real", "v5r30", "v4", "mix"])
            res["d_mix_vs_v5"] = o["mix"] - res["v5_mix"]
            s1o = RS.full_eval(vp.select(*K, "y", "p").join(e.select("s1_id"), on="s1_id", how="semi"),
                               f"{name} stage-1 only", truth, e, detail=False)
            res["stage1_only_mix"] = s1o["mix"]
            r.nums.update(mix=o["mix"], US=o["US"], India=o["India"], pooled=f"{o['pooled']['tau1']}/{o['pooled']['tau2']}",
                          d_mix_vs_v5=res["d_mix_vs_v5"], stage1_only_mix=s1o["mix"])
            C.res_set(["eval_real", name], res)


# ---------------------------------------------------------------------------------------------------------------------
def stage_score(name: str, oofpool: bool = False):
    C.repoint()
    m1, L2 = C.load_s1()
    m2, L3 = C.load_m2(name)
    models = {name: (m2, L3)}
    what = "_oofpool" if oofpool else ""
    with C.Run(f"[{name}] test France scores: v6 stage 1 on the cached v1.1 kept pairs + sub1_sim + cexl_test_France; "
               f"rc from {'the OOF-like pool (diagnostic)' if oofpool else 'ALL test France S1 (v6 full-model p1)'}; "
               f"v6 stage 2") as r:
        rows = R.test_rows_full()
        recs = BTst.france_recs()
        rc = pl.read_parquet(V6 / f"rc_test_France{what}.parquet")
        outs = []
        for cc in V2T._query_chunks(rows, 60_000):
            sc = score_rows_rc(m1, L2, cc, recs, models, rc)
            outs.append(cc.select(*K, "pp", "rk_pp").join(sc, on=K, how="left", maintain_order="left"))
        o = pl.concat(outs)
        ref = pl.read_parquet(C.PRED_V5, columns=K + ["p"]).rename({"p": "p_v5"})
        j = ref.join(o, on=K, how="full", coalesce=True)
        assert o.height == ref.height and j.height == ref.height and j["p1"].null_count() == 0, "row set differs from v5"
        p1f = pl.read_parquet(R.p1_path("test_France"), columns=[*K, "p_full"])
        jj = o.join(p1f, on=K, how="left")
        r.nums["p1_maxabs_vs_p1file"] = float((jj["p1"] - jj["p_full"]).abs().max())
        assert r.nums["p1_maxabs_vs_p1file"] == 0.0
        out = o.select(*K, "pp", "rk_pp", "p1", p2=f"p2_{name}").with_columns(
            p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3))
        path = V6 / f"pred_test_France_{name}{what}.parquet"
        out.write_parquet(path, compression="zstd")
        jj = out.join(ref, on=K)
        r.nums.update(pairs=out.height, rescored=int(out["p2"].is_not_null().sum()),
                      mean_abs_dp_vs_v5=float((jj["p"] - jj["p_v5"]).abs().mean()),
                      share_dp_gt_0_1=float(((jj["p"] - jj["p_v5"]).abs() > 0.1).mean()))
        r.outs.append(C.rel(path))


def stage_taus(name: str, frac: float):
    t = C.ftag(frac)
    ev = C.res_get(["eval", name])
    er = C.res_get(["eval_real", name, name])
    pooled = (float(er["pooled"]["tau1"]), float(er["pooled"]["tau2"]))
    syn = (float(ev["FR_v2"][t]["tuned"]["tau1"]), float(ev["FR_v2"][t]["tuned"]["tau2"]))
    with C.Run(f"[{name}] France taus (v5's rule): syn-tuned {syn} (FR_v2 val at {t}) vs pooled {pooled} (real val) on "
               f"the test France scores, two-tau + one-owner; syn-tuned unless < 1,000 pairs differ") as r:
        sc = pl.read_parquet(V6 / f"pred_test_France_{name}.parquet", columns=K + ["p"])
        ps, pp = V2T.two_tau_one_owner(sc, *syn), V2T.two_tau_one_owner(sc, *pooled)
        diff = ps.join(pp, on=K, how="anti").height + pp.join(ps, on=K, how="anti").height
        choice = "syn" if diff >= 1000 else "pooled"
        tau = syn if choice == "syn" else pooled
        p5 = V2T.two_tau_one_owner(sc, *C.V5_TAUS)
        out = dict(syn_tuned=syn, pooled=pooled, pairs_syn=ps.height, pairs_pooled=pp.height, pairs_differ=diff,
                   choice=choice, tau1=tau[0], tau2=tau[1], eval_frac=frac, pairs_at_v5_taus=p5.height)
        (V6 / f"taus_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        C.res_set(["taus", name], out)
        r.nums.update(**out)
        r.outs.append(C.rel(V6 / f"taus_{name}.json"))
        print(json.dumps(out, indent=1))


def stage_gate(name: str, fracs: list[float]):
    taus = json.loads((V6 / f"taus_{name}.json").read_text(encoding="utf-8"))
    tau = (taus["tau1"], taus["tau2"])
    with C.Run(f"[{name}] GATE: synthetic-France val at the deployed taus {tau} (v5's rule) vs v5 at {C.V5_TAUS} "
               f"({C.V5_REF}), exact scorer; >= v5 - {C.GATE_TOL} on BOTH FR_v2 and FR_b1; also one-owner and thinning "
               f"{fracs}") as r:
        out = {"taus": list(tau), "v5_ref": C.V5_REF, "v5_taus": list(C.V5_TAUS)}
        for tag in ("FR_v2", "FR_b1"):
            es, ts = syn_truth(tag)
            f5 = C.SP.tune_country(v5_synval(tag, 0.0), es, ts, C.V5_TAUS)["f"]
            assert abs(f5 - C.V5_REF[tag]) < 5e-6, (tag, f5)
            for frac in fracs:
                t = C.ftag(frac)
                s6 = pl.read_parquet(C.mdir(name) / f"synval_scores_{tag}_{t}.parquet")
                s5 = v5_synval(tag, frac)
                f6 = C.SP.tune_country(s6.select(*K, "y", "p"), es, ts, tau)["f"]
                f5t = C.SP.tune_country(s5, es, ts, C.V5_TAUS)["f"]
                oo6 = syn_eval_one(s6, es, ts, tau, claims_syn(tag, frac, tau, "v6"))
                oo5 = syn_eval_one(s5, es, ts, C.V5_TAUS, claims_syn(tag, frac, C.V5_TAUS, "v5"))
                out[f"{tag}_{t}"] = dict(v6=f6, v5=f5t, d=f6 - f5t, v6_oo=oo6, v5_oo=oo5, d_oo=oo6 - oo5)
                r.nums.update({f"{tag}_{t}_v6": f6, f"{tag}_{t}_d": f6 - f5t, f"{tag}_{t}_d_oo": oo6 - oo5})
        t0 = C.ftag(fracs[0])
        g = {tag: out[f"{tag}_{t0}"]["d"] >= -C.GATE_TOL for tag in ("FR_v2", "FR_b1")}
        out["gate_primary_frac"] = fracs[0]
        out["gate"] = g
        out["gate_passed"] = all(g.values())
        out["both_positive"] = all(out[f"{tag}_{t0}"]["d"] > 0 for tag in ("FR_v2", "FR_b1"))
        out["oo_both_positive"] = all(out[f"{tag}_{t0}"]["d_oo"] > 0 for tag in ("FR_v2", "FR_b1"))
        r.nums.update(gate_passed=out["gate_passed"], both_positive=out["both_positive"],
                      oo_both_positive=out["oo_both_positive"])
        C.res_set(["gate", name], out)
        print(json.dumps(out, indent=1, default=float))


def stage_heldout(name: str, frac: float):
    """Held-out halves on the synthetic val: S1 split by hash(s1_id, 5) % 2; two-tau tuned on one half (v6 and v5 each
    on their own scores), applied to the other; both directions; exact scorer; with and without one-owner."""
    t = C.ftag(frac)
    with C.Run(f"[{name}] held-out halves (synthetic val at {t}): taus tuned on one half, applied to the other, v6 vs "
               f"v5, both directions") as r:
        out = {}
        for tag in ("FR_v2", "FR_b1"):
            es = C.SP.syn_ents(tag, "val").with_columns(h=(pl.col("s1_id").hash(5) % 2).cast(pl.Int8))
            ts = pl.read_parquet(C.syn_dir(tag) / "truth.parquet").join(es.select("s1_id"), on="s1_id", how="semi")
            sc = {"v6": pl.read_parquet(C.mdir(name) / f"synval_scores_{tag}_{t}.parquet").select(*K, "y", "p"),
                  "v5": v5_synval(tag, frac)}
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
                    foo = syn_eval_one(sb, eb, tb, tau, claims_syn(tag, frac, tau, lab))
                    res[lab] = dict(tau=list(tau), f=f, f_oo=foo)
                o[f"{a_}to{b_}"] = dict(res, d=res["v6"]["f"] - res["v5"]["f"], d_oo=res["v6"]["f_oo"] - res["v5"]["f_oo"])
                r.nums[f"{tag}_{a_}to{b_}_d"] = o[f"{a_}to{b_}"]["d"]
                r.nums[f"{tag}_{a_}to{b_}_d_oo"] = o[f"{a_}to{b_}"]["d_oo"]
            out[tag] = o
        C.res_set(["heldout", name, t], out)
        print(json.dumps(out, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------------------
def stage_pseudo(name: str):
    """The held-out pseudo-fold (France fold 0: 51,515 S1 never trained on) vs the trained folds 1-4: agreement of v6's
    file decisions / scores with v5's confident pseudo labels; the uncertain band (0.02 < p_v5 < 0.98): score movement
    and the pairs that cross the file rule, by pattern group."""
    from src.france import v4_variant as V4V
    C.repoint()
    taus = json.loads((V6 / f"taus_{name}.json").read_text(encoding="utf-8"))
    tau = (taus["tau1"], taus["tau2"])
    with C.Run(f"[{name}] HELD-OUT PSEUDO-FOLD: France fold 0 (never trained on) vs folds 1-4 (trained): agreement with "
               f"v5's confident labels (v6 file rule {tau} + one-owner; p >= 0.5; still confident) and the uncertain "
               f"band's movement by pattern group; bar {C.AGREE_BAR:.0%} agreement on fold 0") as r:
        ps = pl.read_parquet(C.PSEUDO)
        p6 = pl.read_parquet(V6 / f"pred_test_France_{name}.parquet", columns=K + ["p"]).rename({"p": "p_v6"})
        pred6 = V2T.two_tau_one_owner(p6.rename({"p_v6": "p"}), *tau).select(K).with_columns(in6=pl.lit(True))
        f25 = V2V.france_pairs_of(C.FILE25)
        x = (ps.join(p6, on=K, how="left").join(pred6, on=K, how="left").with_columns(pl.col("in6").fill_null(False)))
        assert x["p_v6"].null_count() == 0
        chk = f25.join(x.filter(pl.col("in25")).select(K), on=K, how="anti").height
        assert chk == 0 and int(x["in25"].sum()) == f25.height, "in25 flag != file 25"
        g = V4V.with_group(x.select(K)).select(*K, "group", C.FEAT)
        x = x.join(g, on=K, how="left", maintain_order="left")
        rc = pl.read_parquet(V6 / "rc_test_France.parquet", columns=[*K, "rc_max_oth", "rc_n_oth"])
        x = x.join(rc, on=K, how="left", maintain_order="left")
        x = x.with_columns(fg=pl.when(pl.col("fold") == 0).then(pl.lit("fold0_heldout")).otherwise(pl.lit("folds1_4_trained")))
        out: dict = {"taus": list(tau)}
        for fg in ("fold0_heldout", "folds1_4_trained"):
            z = x.filter(pl.col("fg") == fg)
            pos, neg, unc = z.filter(pl.col("y_pseudo") == 1), z.filter(pl.col("y_pseudo") == 0), z.filter(pl.col("y_pseudo").is_null())
            o = dict(s1=z["s1_id"].n_unique(), pairs=z.height, pos=pos.height, neg=neg.height, uncertain=unc.height)
            o["pos_agree_file"] = float(pos["in6"].mean())
            o["pos_agree_p05"] = float((pos["p_v6"] >= 0.5).mean())
            o["pos_still_ge098"] = float((pos["p_v6"] >= C.POS_P).mean())
            o["neg_agree_file"] = float((~neg["in6"]).mean())
            o["neg_agree_p05"] = float((neg["p_v6"] < 0.5).mean())
            o["neg_still_le002"] = float((neg["p_v6"] <= C.NEG_P).mean())
            o["pos_lost_by_group"] = {k: int(v) for k, v in pos.filter(~pl.col("in6")).group_by("group").len().sort(
                "len", descending=True).iter_rows()}
            o["neg_gained_by_group"] = {k: int(v) for k, v in neg.filter(pl.col("in6")).group_by("group").len().sort(
                "len", descending=True).iter_rows()}
            # uncertain band
            u = unc.with_columns(dp=pl.col("p_v6") - pl.col("p_v5"))
            rm, ad = u.filter(pl.col("in25") & ~pl.col("in6")), u.filter(~pl.col("in25") & pl.col("in6"))
            o["unc"] = dict(n=u.height, in25=int(u["in25"].sum()), in6=int(u["in6"].sum()),
                            mean_abs_dp=float(u["dp"].abs().mean()), mean_dp=float(u["dp"].mean()),
                            to_ge098=float((u["p_v6"] >= C.POS_P).mean()), to_le002=float((u["p_v6"] <= C.NEG_P).mean()),
                            still_uncertain=float(((u["p_v6"] > C.NEG_P) & (u["p_v6"] < C.POS_P)).mean()),
                            corr_p5_p6=float(np.corrcoef(u["p_v5"].to_numpy(), u["p_v6"].to_numpy())[0, 1]),
                            removed=rm.height, added=ad.height,
                            removed_per_1000_s1=1000.0 * rm.height / o["s1"], added_per_1000_s1=1000.0 * ad.height / o["s1"],
                            removed_sh_competitor_ge05=float((rm["rc_max_oth"] >= 0.5).mean()) if rm.height else None,
                            added_sh_competitor_ge05=float((ad["rc_max_oth"] >= 0.5).mean()) if ad.height else None)

            def bygroup(d):
                t = d.group_by("group").agg(n=pl.len(), p_v5=pl.col("p_v5").mean(), p_v6=pl.col("p_v6").mean(),
                                            sh_comp05=(pl.col("rc_max_oth") >= 0.5).mean()).sort("n", descending=True)
                return {dd["group"]: {k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in dd.items() if k != "group"}
                        for dd in t.to_dicts()}
            o["unc_removed_by_group"] = bygroup(rm)
            o["unc_added_by_group"] = bygroup(ad)
            o["unc_by_group"] = bygroup(u)
            # all decisions vs file 25 (per 1000 S1) -- the same effect on unseen and trained S1?
            o["all_removed_vs_25"] = int((z["in25"] & ~z["in6"]).sum())
            o["all_added_vs_25"] = int((~z["in25"] & z["in6"]).sum())
            o["all_changed_per_1000_s1"] = 1000.0 * (o["all_removed_vs_25"] + o["all_added_vs_25"]) / o["s1"]
            out[fg] = o
        h = out["fold0_heldout"]
        out["agree_gate"] = {"pos_agree_file": h["pos_agree_file"], "neg_agree_file": h["neg_agree_file"],
                             "bar": C.AGREE_BAR,
                             "passed": h["pos_agree_file"] >= C.AGREE_BAR and h["neg_agree_file"] >= C.AGREE_BAR}
        out["effect_ratio_heldout_vs_trained"] = {
            "unc_removed_per_1000": [h["unc"]["removed_per_1000_s1"], out["folds1_4_trained"]["unc"]["removed_per_1000_s1"]],
            "unc_added_per_1000": [h["unc"]["added_per_1000_s1"], out["folds1_4_trained"]["unc"]["added_per_1000_s1"]],
            "all_changed_per_1000": [h["all_changed_per_1000_s1"], out["folds1_4_trained"]["all_changed_per_1000_s1"]]}
        C.res_set(["pseudo_fold", name], out)
        (V6 / f"pseudo_fold_{name}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        x.write_parquet(V6 / f"pseudo_fold_{name}_pairs.parquet")
        r.nums.update(fold0_pos_agree_file=h["pos_agree_file"], fold0_neg_agree_file=h["neg_agree_file"],
                      fold0_pos_agree_p05=h["pos_agree_p05"], fold0_neg_agree_p05=h["neg_agree_p05"],
                      fold0_unc_removed=h["unc"]["removed"], fold0_unc_added=h["unc"]["added"],
                      fold0_all_changed_per_1000=h["all_changed_per_1000_s1"],
                      trained_all_changed_per_1000=out["folds1_4_trained"]["all_changed_per_1000_s1"],
                      agree_gate=out["agree_gate"]["passed"])
        print(json.dumps(out, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------------------
def stage_bag(names: list[str], out_name: str, fracs: list[float]):
    """Mean of the stage-2 seeds' final scores (stage 1 shared): synthetic val (per thinning) + test France."""
    md = C.mdir(out_name)
    with C.Run(f"[{out_name}] bag = mean final p of {names} (synthetic val at {fracs} + test France); at v5's taus vs "
               f"the single seed {names[0]}") as r:
        out = {"names": names}
        for tag in ("FR_v2", "FR_b1"):
            es, ts = syn_truth(tag)
            for frac in fracs:
                t = C.ftag(frac)
                parts = [pl.read_parquet(C.mdir(n) / f"synval_scores_{tag}_{t}.parquet").select(*K, "y", "p") for n in names]
                for p_ in parts[1:]:
                    assert p_.select(K).equals(parts[0].select(K))
                bag = parts[0].with_columns(p=pl.mean_horizontal([p_["p"] for p_ in parts]))
                bag.write_parquet(md / f"synval_scores_{tag}_{t}.parquet")
                fb = C.SP.tune_country(bag, es, ts, C.V5_TAUS)["f"]
                fs = [C.SP.tune_country(p_, es, ts, C.V5_TAUS)["f"] for p_ in parts]
                out[f"{tag}_{t}"] = dict(bag=fb, seeds=fs, d_vs_seed0=fb - fs[0], tuned=C.SP.tune_country(bag, es, ts))
                r.nums[f"{tag}_{t}_bag_d_vs_s0"] = fb - fs[0]
                r.nums[f"{tag}_{t}_seeds"] = "/".join(f"{f:.5f}" for f in fs)
        tp = [V6 / f"pred_test_France_{n}.parquet" for n in names]
        if all(p.exists() for p in tp):
            parts = [pl.read_parquet(p) for p in tp]
            for p_ in parts[1:]:
                assert p_.select(K).equals(parts[0].select(K))
            bag = parts[0].with_columns(p2=pl.mean_horizontal([p_["p2"] for p_ in parts]),
                                        p=pl.mean_horizontal([p_["p"] for p_ in parts]))
            bag.write_parquet(V6 / f"pred_test_France_{out_name}.parquet", compression="zstd")
            r.outs.append(C.rel(V6 / f"pred_test_France_{out_name}.parquet"))
            out["test_scored"] = True
        (md / "meta.json").write_text(json.dumps(dict(bag_of=names), indent=1))
        C.res_set(["bag", out_name], out)
        print(json.dumps(out, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--name", default="v6")
    ap.add_argument("--names", default="v6,v6s1,v6s2")
    ap.add_argument("--out", default="v6bag")
    ap.add_argument("--real-thin", type=float, default=C.REAL_THIN)
    ap.add_argument("--fr-thin", type=float, default=C.FR_THIN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fracs", default="0,0.3,0.5")
    ap.add_argument("--frac", type=float, default=0.0)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--oofpool", action="store_true")
    a = ap.parse_args(argv)
    fracs = [float(x) for x in a.fracs.split(",")]
    if a.stage == "train":
        stage_train(a.name, a.seed, a.real_thin, a.fr_thin)
    elif a.stage == "eval":
        stage_eval(a.name, fracs, real=not a.no_real)
    elif a.stage == "score":
        stage_score(a.name, a.oofpool)
    elif a.stage == "taus":
        stage_taus(a.name, a.frac)
    elif a.stage == "gate":
        stage_gate(a.name, fracs)
    elif a.stage == "heldout":
        stage_heldout(a.name, a.frac)
    elif a.stage == "pseudo":
        stage_pseudo(a.name)
    elif a.stage == "bag":
        stage_bag(a.names.split(","), a.out, fracs)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
