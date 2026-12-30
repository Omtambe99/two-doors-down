"""cf step B: the t01 matcher (stage 1 -> stage 2 + rc) re-run on the cheap-filter SURVIVORS only.

Variant dir VD = data_cache/t01/cf/<tag>/ (--tag), thresholds --theta-us / --theta-in (survivor rule of
src/cf/frontier.survivors: top-1 by filter score + filter score >= theta[country]).
  surv   survivor keys: train (OOF filter scores), val, test US/India (full filter model)
  p1     stage-1 p on survivors: the op's p (OOF for training rows, s1_full for val/test) EXCEPT rows whose query-gap
         features ce_gap_q / cexl_gap_q change because the query max was dropped: those are re-scored with the SAME
         stage-1 models (fold model k for training fold k, s1_full for val/test) on gaps recomputed over survivors
  s2     stage-2 base features on survivors with p1 >= 0.001 (baseline_v12full.s2_features_for; test: the same
         stage2.s2_features on the dumped test rows) with the recomputed gaps
  rc     rc features, claimant pool = survivors only: train pool thinned 30% (hash seed 7) + val full-model p; val at
         30% (eval seed 3); test = all test survivors of the country
  train  rc stage-2 model s0 retrained (baseline_v12full.train_s2_lowmem, 129 features, lr 0.04, seed 0, <= 8000
         rounds) + val predictions at 30%; also the 'reuse' arm = the existing s2rc_model_s0 on the survivor rows
  eval   rc Evaluator exactly as rc_run.stage_eval (taus tuned in-sample at 30% then fixed, one-owner vs 30%-thinned
         training claimants (survivors' OOF p, the op's claim taus), held-out halves) + gate
  test   test scores on survivors: p = new p2 where rescored, p1 * 1e-3 elsewhere -> scores_test_<C>.parquet

  python -m src.cf.matcher surv,p1,s2,rc,train,eval,test --tag v1 --theta-us 0.01 --theta-in 0.01
"""
from __future__ import annotations

from src.cf import common as CC  # noqa: I001

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.v1 import rc_features as RCF  # noqa: E402

C = CC.C
K = CC.K
CTRY = pl.when(pl.col("universe") == "IN").then(pl.lit("India")).otherwise(pl.lit("US"))
GATE = dict(t30=0.990973, heldout=0.990928, US=0.9916407824358056 - 0.0001, India=0.9905182894718159 - 0.0001)
A = None
VD = None
_V12 = None


def V12():
    """baseline_v12full configured ONCE per process for the op with the survivor extras (recomputed gaps)."""
    global _V12
    if _V12 is None:
        _V12 = C.configure_v12f(extras=True, extra_paths=[VD / "extras_surv.parquet"])
        assert len(_V12.L2_FEATS) == 76, len(_V12.L2_FEATS)
    return _V12


# ---------------------------------------------------------------------------------------------------------------------
def stage_surv():
    from src.cf.frontier import survivors
    th = {"US": A.theta_us, "India": A.theta_in}
    with CC.Step(f"[{A.tag}] survivors theta {th}"):
        info = {}
        for role in ("train", "val"):
            fs = pl.read_parquet(CC.CF / f"fs_{role}.parquet").with_columns(country=CTRY)
            sv = survivors(fs, th)
            sv.select(K).write_parquet(VD / f"surv_{role}.parquet")
            for c in ("US", "India"):
                a, b = fs.filter(pl.col("country") == c), sv.filter(pl.col("country") == c)
                info[f"{role}_{c}"] = dict(kept=a.height, surv=b.height, s1=a["s1_id"].n_unique(),
                                           cps_before=a.height / a["s1_id"].n_unique(),
                                           cps=b.height / a["s1_id"].n_unique(),
                                           recall=float(b["y"].sum() / a["y"].sum()))
        for c in ("US", "India"):
            fs = pl.read_parquet(CC.CF / f"fs_test_{c}.parquet").with_columns(country=pl.lit(c))
            sv = survivors(fs, th)
            sv.select(K).write_parquet(VD / f"surv_test_{c}.parquet")
            info[f"test_{c}"] = dict(kept=fs.height, surv=sv.height, s1=fs["s1_id"].n_unique(),
                                     cps_before=fs.height / fs["s1_id"].n_unique(),
                                     cps=sv.height / fs["s1_id"].n_unique())
        CC.res_set(["matcher", A.tag, "surv"], dict(theta=th, **info))
        CC.log(f"[{A.tag}] survivors: " + "; ".join(f"{k} {v['cps_before']:.3f}->{v['cps']:.3f}" for k, v in info.items()))


# ---------------------------------------------------------------------------------------------------------------------
def gaps_over(x: pl.DataFrame) -> pl.DataFrame:
    return x.with_columns((pl.col("ce").max().over("s1_id") - pl.col("ce")).cast(pl.Float32).alias("ce_gap_q_new"),
                          (pl.col("cexl").max().over("s1_id") - pl.col("cexl")).cast(pl.Float32).alias("cexl_gap_q_new"))


def stage_p1():
    import lightgbm as lgb
    import src.baseline_v1 as V
    with CC.Step(f"[{A.tag}] p1: gaps recomputed over survivors, changed rows re-scored with the op's stage-1 models"):
        ex = pl.read_parquet(CC.EXTRAS_ORIG[0], columns=[*K, "ce", "ce_gap_q"]).join(
            pl.read_parquet(CC.EXTRAS_ORIG[1], columns=[*K, "cexl", "cexl_gap_q"]), on=K, how="full", coalesce=True)
        sv = {r: pl.read_parquet(VD / f"surv_{r}.parquet") for r in ("train", "val")}
        for c in ("US", "India"):
            sv[f"test_{c}"] = pl.read_parquet(VD / f"surv_test_{c}.parquet")
        info, outs = {}, []
        # identity check on val: the gap over the full t01 kept set == the stored gap
        vk = pl.read_parquet(CC.ORIG_D / "valpred.parquet", columns=K)
        chk = gaps_over(ex.join(vk, on=K, how="semi"))
        info["val_gap_repro_maxabs"] = float(max((chk["ce_gap_q_new"] - chk["ce_gap_q"]).abs().max(),
                                                 (chk["cexl_gap_q_new"] - chk["cexl_gap_q"]).abs().max()))
        del chk, vk
        newx = {}
        for r, s in sv.items():
            x = gaps_over(ex.join(s, on=K, how="semi"))
            assert x.height == s.height and x["ce"].null_count() == 0 and x["cexl"].null_count() == 0, (r, x.height,
                                                                                                         s.height)
            ch = ((x["ce_gap_q_new"] != x["ce_gap_q"]) | (x["cexl_gap_q_new"] != x["cexl_gap_q"]))
            x = x.with_columns(changed=ch)
            info[f"{r}_rows"], info[f"{r}_changed"] = x.height, int(ch.sum())
            newx[r] = x
            outs.append(x.select(*K, "ce", ce_gap_q="ce_gap_q_new", cexl="cexl", cexl_gap_q="cexl_gap_q_new"))
        del ex
        pl.concat(outs).write_parquet(VD / "extras_surv.parquet")
        del outs
        gc.collect()
        V12F = V12()
        L2 = list(V12F.L2_FEATS)
        m1 = lgb.Booster(model_file=str(CC.ORIG_D / "s1_full.txt"))
        assert m1.feature_name() == L2
        # train (OOF): fold model k on fold k
        oof = pl.read_parquet(CC.ORIG_D / "oof.parquet").join(sv["train"], on=K, how="semi")
        chg = oof.join(newx["train"].filter("changed").select(K), on=K, how="semi")
        if chg.height:
            rows = V12F._rows_for(chg.select(*K, "universe"), L2, "train")
            rows = rows.join(chg.select(*K, "fold"), on=K, how="left", maintain_order="left")
            pn = np.full(rows.height, np.nan)
            for k in (1, 2, 3, 4):
                sel = (rows["fold"] == k).to_numpy()
                if sel.any():
                    mk = lgb.Booster(model_file=str(CC.ORIG_D / f"s1_fold{k}.txt"))
                    pn[sel] = V.predict_np(mk, V.to_matrix(rows.filter(pl.col("fold") == k), L2))
            assert not np.isnan(pn).any()
            upd = rows.select(K).with_columns(p_new=pl.Series(pn))
            oof = oof.join(upd, on=K, how="left", maintain_order="left")
            info["train_p_absdelta_mean_changed"] = float((oof["p_new"] - oof["p"]).abs().mean())
            info["train_changed_cross_0001"] = int(((oof["p_new"] >= 0.001) != (oof["p"] >= 0.001)).fill_null(False).sum())
            oof = oof.with_columns(p=pl.coalesce("p_new", "p")).drop("p_new")
        oof.write_parquet(VD / "oof.parquet")
        # val: s1_full
        vp = pl.read_parquet(CC.ORIG_D / "valpred.parquet").join(sv["val"], on=K, how="semi")
        chg = vp.join(newx["val"].filter("changed").select(K), on=K, how="semi")
        if chg.height:
            rows = V12F._rows_for(chg.select(*K, "universe"), L2, "val")
            upd = rows.select(K).with_columns(p_new=pl.Series(V.predict_np(m1, V.to_matrix(rows, L2))))
            vp = vp.join(upd, on=K, how="left", maintain_order="left")
            info["val_p_absdelta_mean_changed"] = float((vp["p_new"] - vp["p"]).abs().mean())
            info["val_changed_cross_0001"] = int(((vp["p_new"] >= 0.001) != (vp["p"] >= 0.001)).fill_null(False).sum())
            vp = vp.with_columns(p=pl.coalesce("p_new", "p")).drop("p_new")
        vp.write_parquet(VD / "valpred.parquet")
        # test: s1_full on the dumped rows with the new gaps
        for c in ("US", "India"):
            nx = newx[f"test_{c}"]
            tr = (pl.read_parquet(CC.CF / f"test_rows_{c}.parquet").join(sv[f"test_{c}"], on=K, how="semi")
                  .drop("ce", "ce_gap_q", "cexl", "cexl_gap_q")
                  .join(nx.select(*K, "ce", "changed", ce_gap_q="ce_gap_q_new", cexl="cexl",
                                  cexl_gap_q="cexl_gap_q_new"), on=K, how="left", maintain_order="left"))
            assert tr.height == sv[f"test_{c}"].height and tr["ce_gap_q"].null_count() == 0
            cm = tr["changed"].to_numpy()
            p1_old = tr["p1"].to_numpy()
            p1 = p1_old.copy()
            if cm.any():
                p1[cm] = V.predict_np(m1, V.to_matrix(tr.filter(pl.col("changed")), L2))
                info[f"test_{c}_p_absdelta_mean_changed"] = float(np.abs(p1[cm] - p1_old[cm]).mean())
            info[f"test_{c}_cross_0001"] = int(((p1 >= 0.001) != (p1_old >= 0.001)).sum())
            tr = tr.with_columns(p1=pl.Series(p1, dtype=pl.Float64)).drop("changed")
            tr.write_parquet(VD / f"test_rows_surv_{c}.parquet")
            del tr, nx
            gc.collect()
        CC.res_set(["matcher", A.tag, "p1"], info)
        CC.log(f"[{A.tag}] p1: {json.dumps(info)}")


# ---------------------------------------------------------------------------------------------------------------------
def stage_s2():
    import src.baseline_v1 as V
    from src.v1 import stage2 as S2
    V12F = V12()
    info = {}
    with CC.Step(f"[{A.tag}] s2 features train/val (p1 >= 0.001 among survivors)"):
        for tag, src in (("train", "oof.parquet"), ("val", "valpred.parquet")):
            k = pl.read_parquet(VD / src)
            f = V12F.s2_features_for(k, tag)
            f.write_parquet(VD / f"s2_{tag}.parquet")
            info[tag] = dict(rows_in=k.height, rows_s2=f.height, pos_in=int(k["y"].sum()), pos_s2=int(f["y"].sum()))
            del f, k
            gc.collect()
    with CC.Step(f"[{A.tag}] s2 features test (p1 >= 0.001 among survivors)"):
        L2 = list(V12F.L2_FEATS)
        for c in ("US", "India"):
            tr = pl.read_parquet(VD / f"test_rows_surv_{c}.parquet").filter(pl.col("p1") >= V.P_FLOOR)
            tr = tr.select(*K, pl.lit(c).alias("universe"), pl.lit(c).alias("country"), *L2, p=pl.col("p1"))
            recs = V.load_recs("test", tr["rec_id"])
            f = S2.s2_features(V.s2_input(tr), recs)
            f.write_parquet(VD / f"s2_test_{c}.parquet")
            info[f"test_{c}"] = dict(rows_s2=f.height, rows_in=tr.height)
            del tr, recs, f
            gc.collect()
    CC.res_set(["matcher", A.tag, "s2"], info)
    CC.log(f"[{A.tag}] s2: {json.dumps(info)}")


# ---------------------------------------------------------------------------------------------------------------------
def load_oof():
    return pl.read_parquet(VD / "oof.parquet", columns=[*K, "universe", "country", "p"])


def load_vp(cols=(*K, "y", "universe", "p")):
    return pl.read_parquet(VD / "valpred.parquet", columns=list(cols))


def stage_rc():
    info = {}
    with CC.Step(f"[{A.tag}] rc features (claimant pools = survivors only)"):
        oof, vp = load_oof(), load_vp()
        pool = RCF.val_pool(oof.select(*K, "universe", "p"), vp, RCF.TRAIN_THIN, RCF.TRAIN_SEEDS[0])
        rows = pl.read_parquet(VD / "s2_train.parquet", columns=[*K, "universe", "p"])
        f = RCF.rc_features(rows, pool)
        assert f.height == rows.height and f["rc_max_oth"].null_count() == 0
        f.write_parquet(VD / "rc_train_s0.parquet")
        info["train"] = dict(rows=f.height, pool=pool.height, n_oth=float(f["rc_n_oth"].cast(pl.Float64).mean()))
        rows = pl.read_parquet(VD / "s2_val.parquet", columns=[*K, "universe", "country", "p"])
        pool = RCF.val_pool(oof.select(*K, "universe", "p"), vp, 0.3, RCF.EVAL_SEED)
        f = RCF.rc_features(rows, pool)
        assert f.height == rows.height and f["rc_max_oth"].null_count() == 0
        f.write_parquet(VD / "rc_val_t30.parquet")
        info["val_t30"] = dict(rows=f.height, pool=pool.height, n_oth=float(f["rc_n_oth"].cast(pl.Float64).mean()))
        for c in ("US", "India"):
            t = pl.read_parquet(VD / f"test_rows_surv_{c}.parquet", columns=[*K, "p1"]).select(
                *K, universe=pl.lit(c), p=pl.col("p1"))
            f = RCF.rc_features(t, t)
            assert f.height == t.height and f["rc_max_oth"].null_count() == 0 and int((f["rc_n_oth"] < 0).sum()) == 0
            f.write_parquet(VD / f"rc_test_{c}.parquet")
            info[f"test_{c}"] = dict(rows=f.height, n_oth=float(f["rc_n_oth"].cast(pl.Float64).mean()))
    CC.res_set(["matcher", A.tag, "rc"], info)
    CC.log(f"[{A.tag}] rc: {json.dumps(info)}")


def base_features() -> list[str]:
    import lightgbm as lgb
    return lgb.Booster(model_file=str(CC.ORIG_D / "s2_model.txt")).feature_name()


def stage_train():
    import lightgbm as lgb
    import src.baseline_v1 as V
    V12F = V12()
    fb = base_features()
    feats = fb + RCF.RC_FEATS
    mpath = VD / "s2rc_model_s0.txt"
    with CC.Step(f"[{A.tag}] rc stage-2 train s0 ({len(feats)} features, lr 0.04, seed 0, <= 8000 rounds)"):
        tr = pl.read_parquet(VD / "s2_train.parquet", columns=list(dict.fromkeys([*K, "y"] + fb)))
        n0 = tr.height
        tr = tr.join(pl.read_parquet(VD / "rc_train_s0.parquet"), on=K, how="left", maintain_order="left")
        assert tr.height == n0 and tr["rc_max_oth"].null_count() == 0
        t1 = time.time()
        m, best, hl = V12F.train_s2_lowmem(tr, feats, seed=0, max_rounds=8000,
                                           params={"learning_rate": 0.04, "num_threads": C.N_THREADS})
        m.save_model(str(mpath))
        CC.res_set(["matcher", A.tag, "train"], dict(rows=n0, best_iter=best, trees=m.num_trees(), holdout_logloss=hl,
                                                     train_s=round(time.time() - t1)))
        del tr, m
        gc.collect()
    with CC.Step(f"[{A.tag}] rc stage-2 val predictions (new s0 + reuse of the op's s2rc_model_s0)"):
        va = pl.read_parquet(VD / "s2_val.parquet", columns=list(dict.fromkeys([*K, "y", "universe", "country", "sub",
                                                                               "p"] + fb)))
        x = va.join(pl.read_parquet(VD / "rc_val_t30.parquet"), on=K, how="left", maintain_order="left")
        assert x["rc_max_oth"].null_count() == 0
        X = V.to_matrix(x, feats)
        for arm, mp in (("s0", mpath), ("reuse", CC.ORIG_RC / "s2rc_model_s0.txt")):
            m = lgb.Booster(model_file=str(mp))
            assert m.feature_name() == feats
            x.select(*K, "y", "universe", "country", "sub", p1=pl.col("p")).with_columns(
                p2=pl.Series(V.predict_np(m, X))).write_parquet(VD / f"s2rcpred_val_{arm}_t30.parquet")


# ---------------------------------------------------------------------------------------------------------------------
def evaluator(oof_src: str = "surv"):
    import src.baseline_v0 as B0
    from src.split import truth_pairs
    E = B0.eval_ents()
    truth = truth_pairs(E.select("s1_id")).select(K)
    b = json.loads((CC.T01 / "v12full_v11res.json").read_text(encoding="utf-8"))["ops"]["t01full_ce2x"]["eval"]
    claim_taus = {"US": tuple(b["tau_US"]), "India": tuple(b["tau_India"])}
    oof = load_oof() if oof_src == "surv" else pl.read_parquet(CC.ORIG_D / "oof.parquet",
                                                                columns=[*K, "universe", "country", "p"])
    return RCF.Evaluator(E, truth, oof, claim_taus)


def stage_eval():
    ref = json.loads((CC.T01 / "gate.json").read_text(encoding="utf-8"))
    out = {"ref": {"t30": ref["rc_s0_t30"], "US": ref["US"], "India": ref["India"], "heldout": ref["heldout_t30"],
                   "heldout_dirs": ref["heldout_dirs"], "taus": ref["taus"]}, "gate_bars": GATE}
    with CC.Step(f"[{A.tag}] eval (rc Evaluator, taus in-sample at 30%, one-owner vs survivors' 30%-thinned claims, "
                 f"held-out halves)"):
        ev = evaluator("surv")
        vp = load_vp((*K, "y", "p"))
        for arm in ("s0", "reuse"):
            X = RCF.final_scores(vp, pl.read_parquet(VD / f"s2rcpred_val_{arm}_t30.parquet", columns=[*K, "y", "p2"]))
            taus = ev.tune(X)
            a = {"taus": {k: list(v) for k, v in taus.items()}}
            a["t30"] = ev.fixed(X, taus, 0.3)
            a["heldout_t30"] = ev.heldout(X, 0.3)
            a["npred"] = a["t30"]["npred"]
            out[arm] = a
            CC.log(f"[{A.tag}] eval {arm}: t30 {a['t30']['mix']:.6f} (US {a['t30']['US']:.6f}, India "
                   f"{a['t30']['India']:.6f}) held-out {a['heldout_t30']['mix']:.6f} "
                   f"({a['heldout_t30']['dir_01to23']:.6f} / {a['heldout_t30']['dir_23to01']:.6f}) taus {a['taus']}")
        # the same s0 predictions judged with the op's ORIGINAL claimant set (all t01 training pairs)
        ev0 = evaluator("orig")
        X = RCF.final_scores(vp, pl.read_parquet(VD / "s2rcpred_val_s0_t30.parquet", columns=[*K, "y", "p2"]))
        t = {k: tuple(v) for k, v in out["s0"]["taus"].items()}
        out["s0_origclaims_t30"] = ev0.fixed(X, t, 0.3)
        s0 = out["s0"]
        g = dict(t30=s0["t30"]["mix"] >= GATE["t30"], heldout=s0["heldout_t30"]["mix"] >= GATE["heldout"],
                 US=s0["t30"]["US"] >= GATE["US"], India=s0["t30"]["India"] >= GATE["India"])
        out["gate"] = {k: bool(v) for k, v in g.items()}
        out["gate_pass"] = bool(all(g.values()))
        out["delta"] = dict(t30=s0["t30"]["mix"] - ref["rc_s0_t30"], US=s0["t30"]["US"] - ref["US"],
                            India=s0["t30"]["India"] - ref["India"],
                            heldout=s0["heldout_t30"]["mix"] - ref["heldout_t30"])
        CC.res_set(["matcher", A.tag, "eval"], out)
        CC.log(f"[{A.tag}] GATE {'PASS' if out['gate_pass'] else 'FAIL'} {out['gate']} delta {out['delta']}")


def stage_test():
    import lightgbm as lgb
    import src.baseline_v1 as V
    fb = base_features()
    feats = fb + RCF.RC_FEATS
    m = lgb.Booster(model_file=str(VD / "s2rc_model_s0.txt"))
    assert m.feature_name() == feats
    with CC.Step(f"[{A.tag}] test scores on survivors (new s0 model)"):
        info = {}
        for c in ("US", "India"):
            t = pl.read_parquet(VD / f"test_rows_surv_{c}.parquet", columns=[*K, "p1"])
            f = pl.read_parquet(VD / f"s2_test_{c}.parquet")
            f = f.join(pl.read_parquet(VD / f"rc_test_{c}.parquet"), on=K, how="left", maintain_order="left")
            assert f["rc_max_oth"].null_count() == 0
            p2 = V.predict_np(m, V.to_matrix(f, feats))
            s = (t.join(f.select(K).with_columns(p2=pl.Series(p2, dtype=pl.Float64)), on=K, how="left")
                 .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3)))
            assert s.height == t.height
            s.write_parquet(VD / f"scores_test_{c}.parquet")
            info[c] = dict(pairs=s.height, s1=s["s1_id"].n_unique(), rescored=int(s["p2"].is_not_null().sum()))
        CC.res_set(["matcher", A.tag, "test"], info)
        CC.log(f"[{A.tag}] test: {json.dumps(info)}")


STAGES = {"surv": stage_surv, "p1": stage_p1, "s2": stage_s2, "rc": stage_rc, "train": stage_train,
          "eval": stage_eval, "test": stage_test}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--theta-us", type=float, default=None)
    ap.add_argument("--theta-in", type=float, default=None)
    A = ap.parse_args()
    VD = CC.CF / A.tag
    VD.mkdir(parents=True, exist_ok=True)
    thp = VD / "theta.json"
    if A.theta_us is None:
        th = json.loads(thp.read_text())
        A.theta_us, A.theta_in = th["US"], th["India"]
    else:
        if thp.exists():
            th = json.loads(thp.read_text())
            assert (th["US"], th["India"]) == (A.theta_us, A.theta_in), f"tag {A.tag} has other thetas {th}"
        thp.write_text(json.dumps({"US": A.theta_us, "India": A.theta_in}))
    CC.say(f"matcher tag {A.tag} thetas US {A.theta_us} India {A.theta_in}")
    for st in A.stages.split(","):
        STAGES[st]()
        gc.collect()
