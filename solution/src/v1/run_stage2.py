"""Driver for v1 phase A3 (stage-2 extension model). Report: eda_outputs/04c_stage2.md, log: 04c_stage2.log.

  python -m src.v1.run_stage2 --stages diag        # v0 extension-bucket anatomy + oracle bounds (v0 valpred)
  python -m src.v1.run_stage2 --stages oof         # stage-1: 4 OOF fold models (folds 1-4) + full model, val preds
  python -m src.v1.run_stage2 --stages feats       # stage-2 features for train (OOF p) and val (full p)
  python -m src.v1.run_stage2 --stages train2,predict2 [--variants full,full_num]  # stage-2 LightGBM -> val preds
  python -m src.v1.run_stage2 --stages eval        # thresholds (full fold 0), held-out half, breakdown, error types
  python -m src.v1.run_stage2 --stages rule        # rule alternative: add near-duplicates of the accepted top-1
  python -m src.v1.run_stage2 --stages moved,imp   # per-entity transitions stage-1 -> adopted stage-2; importance
Threads: S2_THREADS (default 8). Everything reads data_cache/03d (v0 artifacts, read-only), writes data_cache/v1.
"""
from __future__ import annotations

import argparse
import gc
import json
import time

from src.v1.stage2 import (B, LGB_PARAMS, N_THREADS, OUT, S1_FEATURES, S1_ROUNDS, S2_FEATURES, S2_FEATURES_NUM, V0,  # noqa
                           WORK, Run,
                           load_pairs, load_records, np, pl, rss_gb, s2_features, say, split_meta, train_s1)
from src.scorer import breakdown, per_entity_f05  # noqa: E402
from src.split import truth_pairs  # noqa: E402

RES = OUT / "04c_results.json"
MIX = {"US": 0.45, "India": 0.55}


def save_res(upd: dict):
    r = json.loads(RES.read_text()) if RES.exists() else {}
    r.update(upd)
    RES.write_text(json.dumps(r, indent=1, default=float))


def load_res() -> dict:
    return json.loads(RES.read_text()) if RES.exists() else {}


# ======================================================================================================================
# Stage 1 OOF
# ======================================================================================================================
def stage_oof(with_fold_val: bool = True):
    import lightgbm as lgb
    with Run("stage1 OOF: load training pairs (folds 1-4)") as r:
        tr = load_pairs("train", S1_FEATURES + ["s1_id", "rec_id", "y"])
        keys = tr.select("s1_id", "rec_id", "y", "fold", "universe", "country")
        X = tr.select(S1_FEATURES).to_numpy().astype(np.float32)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        del tr
        gc.collect()
        r.nums.update(rows=X.shape[0], queries=keys["s1_id"].n_unique(), pos_rate=float(y.mean()),
                      **{f"rows_fold{k}": int((fold == k).sum()) for k in (1, 2, 3, 4)})
    p_oof = np.full(X.shape[0], np.nan)
    for k in (1, 2, 3, 4):
        path = WORK / f"s1_fold{k}.txt"
        with Run(f"stage1 OOF fold {k}: train on folds != {k} ({S1_ROUNDS} rounds, v0 params minus ctry_code), "
                 f"predict fold {k}") as r:
            if path.exists():
                m = lgb.Booster(model_file=str(path))
            else:
                msk = fold != k
                m = train_s1(X[msk], y[msk])
                m.save_model(str(path))
                del msk
                gc.collect()
            te = fold == k
            p_oof[te] = m.predict(X[te], num_threads=N_THREADS)
            from sklearn.metrics import roc_auc_score
            r.nums.update(train_rows=int((fold != k).sum()), pred_rows=int(te.sum()),
                          auc=float(roc_auc_score(y[te], p_oof[te])))
            r.outs.append(str(path.relative_to(B.ROOT)))
            del m
    assert not np.isnan(p_oof).any()
    keys.with_columns(p=pl.Series(p_oof)).write_parquet(WORK / "s1_oof.parquet")
    say("wrote s1_oof.parquet")
    path = WORK / "s1_full.txt"
    with Run(f"stage1 full: train on all folds 1-4 ({S1_ROUNDS} rounds, no ctry_code)") as r:
        if path.exists():
            m = lgb.Booster(model_file=str(path))
        else:
            m = train_s1(X, y)
            m.save_model(str(path))
        r.outs.append(str(path.relative_to(B.ROOT)))
    del X, y, fold, keys
    gc.collect()
    with Run("stage1 predict val (fold 0) with the full model" + (" + the 4 fold models" if with_fold_val else "")) as r:
        folds = [lgb.Booster(model_file=str(WORK / f"s1_fold{k}.txt")) for k in (1, 2, 3, 4)] if with_fold_val else []
        outs = []
        for U in ("US_A", "US_B", "IN"):
            va = load_pairs("val", S1_FEATURES + ["s1_id", "rec_id", "y"], universes=(U,))
            Xv = va.select(S1_FEATURES).to_numpy().astype(np.float32)
            o = va.select("s1_id", "rec_id", "y", "universe", "country", "sub", "t")
            del va
            o = o.with_columns(p=pl.Series(m.predict(Xv, num_threads=N_THREADS)))
            for k, fm in zip((1, 2, 3, 4), folds):
                o = o.with_columns(pl.Series(f"p_f{k}", fm.predict(Xv, num_threads=N_THREADS)))
            outs.append(o)
            del Xv
            gc.collect()
            say(f"val predicted {U}")
        vp = pl.concat(outs)
        vp.write_parquet(WORK / "s1_val.parquet")
        r.nums.update(val_rows=vp.height)
        r.outs.append("data_cache/v1/s1_val.parquet")


# ======================================================================================================================
# Policies / evaluation helpers (all numbers from the exact scorer, via B.exact_score / per_entity_f05)
# ======================================================================================================================
def ents(sub=None) -> pl.DataFrame:
    return B.eval_ents(sub)


def tune(pairs: pl.DataFrame, e: pl.DataFrame, truth: pl.DataFrame, label: str, fixed: dict | None = None) -> dict:
    """pairs: s1_id, rec_id, p, y (val candidates). Two-tau per country tuned on e (exact-scorer checked)."""
    res = B.tune_and_score(pairs.select("s1_id", "rec_id", "p", "y"), e, truth, fixed=fixed, label=label)
    say(B._fmt(res))
    return res


def summarize(res: dict) -> dict:
    c = res["country"]
    return dict(mix=res["mix_two"], US=c["US"]["f_two"], India=c["India"]["f_two"], US_A=res["universe"]["US_A"],
                US_B=res["universe"]["US_B"], IN=res["universe"]["IN"],
                tau_US=(c["US"]["tau1"], c["US"]["tau2"]), tau_India=(c["India"]["tau1"], c["India"]["tau2"]),
                mix_global=res["mix_global"], pooled=res.get("pooled"))


def heldout_half(pairs: pl.DataFrame, truth: pl.DataFrame, label: str) -> dict:
    """Tune on sub {0,1}, apply to sub {2,3} (and re-tune on {2,3} for reference)."""
    ea, eb = ents([0, 1]), ents([2, 3])
    ra = tune(pairs.join(ea.select("s1_id"), on="s1_id", how="semi"), ea, truth, f"{label} tune sub01")
    fixed = {c: dict(tau1=ra["country"][c]["tau1"], tau2=ra["country"][c]["tau2"], tau=ra["country"][c]["tau"])
             for c in MIX}
    pb = pairs.join(eb.select("s1_id"), on="s1_id", how="semi")
    rb = tune(pb, eb, truth, f"{label} apply to sub23", fixed=fixed)
    rb2 = tune(pb, eb, truth, f"{label} re-tuned on sub23")
    for r in (ra, rb, rb2):
        r.pop("_pe", None)
    return dict(tuned_sub01=summarize(ra), applied_sub23=summarize(rb), retuned_sub23=summarize(rb2),
                transfer_loss=rb2["mix_two"] - rb["mix_two"])


def error_types(pairs: pl.DataFrame, pe: pl.DataFrame) -> pl.DataFrame:
    """v0-style entity error types (eda_outputs/03d_diagnostics.py) for per-entity scores pe (s1_id,t,p,k,f,country)."""
    x = pairs.sort(["s1_id", "p"], descending=[False, True])
    has_true = x.group_by("s1_id").agg(r=pl.col("y").sum())
    top1 = x.group_by("s1_id", maintain_order=True).first().select("s1_id", top_p="p", top_y="y")
    err = (pe.join(has_true, on="s1_id", how="left").join(top1, on="s1_id", how="left")
           .with_columns(pl.col("r").fill_null(0)))
    err = err.with_columns(kind=pl.when(pl.col("t") == 0).then(
        pl.when(pl.col("p") == 0).then(pl.lit("S: singleton kept empty")).otherwise(pl.lit("S: singleton given a match")))
        .when(pl.col("r") == 0).then(pl.lit("N: no true candidate (blocking miss)"))
        .when(pl.col("p") == 0).then(pl.lit("N: left empty (gate rejected)"))
        .when(pl.col("top_y") == 0).then(pl.lit("N: committed, top-1 wrong"))
        .when(pl.col("f") >= 0.999).then(pl.lit("N: committed, perfect"))
        .otherwise(pl.lit("N: committed, top-1 right, extension imperfect")))
    return (err.group_by("country", "kind").agg(n=pl.len(), mean_f=pl.col("f").mean(), mean_t=pl.col("t").mean(),
                                                mean_pred=pl.col("p").mean(), mean_k=pl.col("k").mean())
            .with_columns(share=pl.col("n") / pl.col("n").sum().over("country"),
                          lost_points=100 * (1 - pl.col("mean_f")) * pl.col("n") / pl.col("n").sum().over("country"))
            .sort("country", "kind"))


def ext_anatomy(pairs: pl.DataFrame, pe: pl.DataFrame, tau: dict) -> pl.DataFrame:
    """Within 'top-1 right, extension imperfect' entities: missed true matches (in candidates / not) and extra FPs,
    in lost points split by cause: points lost to FN-in-candidates, FN-not-in-candidates (blocking), FP."""
    x = pairs.sort(["s1_id", "p"], descending=[False, True]).with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
    rows = []
    for c in MIX:
        pc = pe.filter(pl.col("country") == c)
        xc = x.join(pc.select("s1_id"), on="s1_id", how="semi")
        top = xc.filter(pl.col("rk") == 0)
        ok = top.filter((pl.col("y") == 1) & (pl.col("p") >= tau[c][0])).select("s1_id")
        ext = xc.filter(pl.col("rk") > 0).join(ok, on="s1_id", how="semi")
        pred = ext["p"] >= tau[c][1]
        e = (ext.with_columns(pred=pred).group_by("s1_id")
             .agg(fn_c=((pl.col("y") == 1) & ~pl.col("pred")).sum(), fp=((pl.col("y") == 0) & pl.col("pred")).sum(),
                  tp=((pl.col("y") == 1) & pl.col("pred")).sum(), r=pl.col("y").sum()))
        e = pc.join(ok, on="s1_id", how="semi").join(e, on="s1_id", how="left").with_columns(
            pl.col("fn_c", "fp", "tp", "r").fill_null(0))
        # F with (a) candidate FN fixed, (b) FP removed, (c) both  -> attribute lost points
        k, t, p = pl.col("k"), pl.col("t"), pl.col("p")
        e = e.with_columns(
            f_fix_fn=5 * (k + pl.col("fn_c")) / (t + 4 * (p + pl.col("fn_c"))),
            f_fix_fp=5 * k / (t + 4 * (p - pl.col("fp"))),
            f_fix_both=5 * (k + pl.col("fn_c")) / (t + 4 * (p + pl.col("fn_c") - pl.col("fp"))),
        )
        n = pc.height
        rows.append(dict(
            country=c, n_entities=n, n_top1_right=e.height,
            lost_pts_total=100 * float((1 - e["f"]).sum()) / n,
            gain_fix_fn_in_cands=100 * float((e["f_fix_fn"] - e["f"]).sum()) / n,
            gain_fix_fp=100 * float((e["f_fix_fp"] - e["f"]).sum()) / n,
            gain_fix_both=100 * float((e["f_fix_both"] - e["f"]).sum()) / n,
            n_fn_in_cands=int(e["fn_c"].sum()), n_fp=int(e["fp"].sum()),
            n_fn_blocked=int((e["t"] - e["r"]).sum()),
        ))
    return pl.DataFrame(rows)


def stage_diag():
    """v0 valpred: how many points does a perfect extension on the existing candidates recover?"""
    with Run("diag: v0 extension-bucket anatomy on v0 valpred (full fold 0, v0 thresholds)") as r:
        vp = pl.read_parquet(V0 / "valpred.parquet", columns=["s1_id", "rec_id", "y", "p"])
        e = ents()
        truth = truth_pairs(e.select("s1_id"))
        tau = {"US": (0.72, 0.73), "India": (0.68, 0.72)}
        pes = []
        for c in MIX:
            ec = e.filter(pl.col("country") == c)
            f, pe = B.exact_score(vp.join(ec.select("s1_id"), on="s1_id", how="semi"), ec, truth, *tau[c])
            pes.append(pe.join(ec.select("s1_id", "country"), on="s1_id"))
            r.nums[f"v0_{c}"] = f
        pe = pl.concat(pes)
        an = ext_anatomy(vp, pe, tau)
        an.write_csv(OUT / "04c_v0_ext_anatomy.csv")
        say(an)
        et = error_types(vp, pe)
        et.write_csv(OUT / "04c_v0_error_types.csv")
        say(et)
        # stage-1 p of true non-top-1 candidates of top-1-right entities: where do the missed ones sit?
        x = vp.sort(["s1_id", "p"], descending=[False, True]).with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
        x = x.join(e.select("s1_id", "country"), on="s1_id")
        pb = (x.filter(pl.col("rk") > 0).with_columns(
            pbin=pl.col("p").cut([0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.72, 0.9]))
            .group_by("country", "pbin").agg(n=pl.len(), n_true=pl.col("y").sum()).sort("country", "pbin"))
        pb.write_csv(OUT / "04c_v0_rank2plus_pbins.csv")
        say(pb)
        for row in an.iter_rows(named=True):
            for kk in ("lost_pts_total", "gain_fix_fn_in_cands", "gain_fix_fp", "gain_fix_both"):
                r.nums[f"{row['country']}_{kk}"] = row[kk]
        r.outs += ["eda_outputs/04c_v0_ext_anatomy.csv", "eda_outputs/04c_v0_error_types.csv",
                   "eda_outputs/04c_v0_rank2plus_pbins.csv"]


# ======================================================================================================================
# Stage-2 features
# ======================================================================================================================
P_FLOOR = 0.001  # stage 2 rescores candidates with stage-1 p >= P_FLOOR (v0 val: 268 true rank-2+ pairs lie below it);
#                  the others keep their stage-1 p (< 0.001, below every tuned threshold)
S2_ALL = S1_FEATURES + S2_FEATURES


def _with_v0_features(pairs: pl.DataFrame) -> pl.DataFrame:
    """Attach the 41 v0 stage-1 features (data_cache/03d/feat_{U}.parquet) to (s1_id, rec_id) rows."""
    out = []
    for U in ("US_A", "US_B", "IN"):
        k = pairs.filter(pl.col("universe") == U)
        f = (pl.scan_parquet(V0 / f"feat_{U}.parquet").select(["s1_id", "rec_id"] + S1_FEATURES)
             .join(k.select("s1_id", "rec_id").lazy(), on=["s1_id", "rec_id"], how="semi")
             .collect(engine="streaming"))
        out.append(k.join(f, on=["s1_id", "rec_id"], how="left"))
        del f
        gc.collect()
    return pl.concat(out, how="vertical_relaxed")


def build_s2(pairs: pl.DataFrame, tag: str) -> pl.DataFrame:
    """pairs: s1_id, rec_id, y, universe, country, (sub,) p  -> stage-2 feature table written to data_cache/v1."""
    with Run(f"stage2 features [{tag}]: filter p >= {P_FLOOR}, attach v0 features, candidate-vs-candidate sims") as r:
        n0 = pairs.height
        x = pairs.filter(pl.col("p") >= P_FLOOR)
        x = _with_v0_features(x)
        recs = load_records(x["rec_id"])
        f = s2_features(x, recs, verbose=False)
        del recs, x
        gc.collect()
        path = WORK / f"s2_{tag}.parquet"
        f.write_parquet(path)
        r.nums.update(rows_in=n0, rows_rescored=f.height, queries=f["s1_id"].n_unique(),
                      pos_rescored=int(f["y"].sum()), pos_dropped=int(pairs["y"].sum()) - int(f["y"].sum()))
        r.outs.append(str(path.relative_to(B.ROOT)))
    return f


def stage_feats():
    stage_feats_train()
    stage_feats_val()


def stage_feats_train():
    oof = pl.read_parquet(WORK / "s1_oof.parquet")
    build_s2(oof, "train")


def stage_feats_val():
    vp = pl.read_parquet(WORK / "s1_val.parquet")
    build_s2(vp.select("s1_id", "rec_id", "y", "universe", "country", "sub", "p"), "val")
    if "p_f1" in vp.columns:
        vp = vp.with_columns(p=pl.mean_horizontal("p_f1", "p_f2", "p_f3", "p_f4"))
        build_s2(vp.select("s1_id", "rec_id", "y", "universe", "country", "sub", "p"), "valavg")


# ======================================================================================================================
# Stage-2 model
# ======================================================================================================================
S2_VARIANTS = {
    "full": S2_ALL,
    "full_num": S2_ALL + S2_FEATURES_NUM,  # round 2: + record-vs-record number agreement
    "full_num_lr04": S2_ALL + S2_FEATURES_NUM,  # round 2: same features, learning rate 0.04
    "struct_only": S1_FEATURES + S2_FEATURES[:13],  # score structure only, no record-vs-record comparisons
    "no_t1q": [f for f in S2_ALL if not (f.startswith("t1q_") or f.startswith("d_"))],
}


S2_PARAMS = {"full_num_lr04": dict(learning_rate=0.04)}


def train_s2(tr: pl.DataFrame, feats: list[str], seed: int = 0, max_rounds: int = 4000, params: dict | None = None):
    """Early stopping on 10% held-out TRAINING queries (never fold 0), then refit on all training queries."""
    import lightgbm as lgb
    params = dict(LGB_PARAMS, seed=seed, **(params or {}))
    hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.10, seed=seed)
    a = tr.join(hold, on="s1_id", how="anti")
    h = tr.join(hold, on="s1_id", how="semi")
    da = lgb.Dataset(a.select(feats).to_numpy().astype(np.float32), a["y"].to_numpy(), feature_name=feats)
    dh = lgb.Dataset(h.select(feats).to_numpy().astype(np.float32), h["y"].to_numpy(), reference=da,
                     feature_name=feats)
    m = lgb.train(params, da, max_rounds, valid_sets=[dh],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    best = m.best_iteration
    dall = lgb.Dataset(tr.select(feats).to_numpy().astype(np.float32), tr["y"].to_numpy(), feature_name=feats)
    m2 = lgb.train(params, dall, int(best * 1.1))
    return m2, best


def stage_train2(variants=("full", "struct_only", "no_t1q")):
    tr = pl.read_parquet(WORK / "s2_train.parquet")
    info = load_res().get("train2", {})
    for v in variants:
        feats = S2_VARIANTS[v]
        path = WORK / f"s2_model_{v}.txt"
        with Run(f"stage2 train [{v}]: LightGBM (v0 params) on stage-2 rows of training queries (OOF stage-1 p), "
                 f"{len(feats)} features, early stop on 10% held-out training queries, refit on all") as r:
            m, best = train_s2(tr, feats, params=S2_PARAMS.get(v))
            m.save_model(str(path))
            info[v] = dict(train_rows=tr.height, train_pos=int(tr["y"].sum()), best_iter=best, n_features=len(feats))
            r.nums.update(**info[v])
            r.outs.append(str(path.relative_to(B.ROOT)))
            if v in ("full", "full_num"):
                imp = pl.DataFrame({"feature": feats, "gain": m.feature_importance("gain")}).with_columns(
                    share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
                ipath = "04c_s2_importance.csv" if v == "full" else f"04c_s2_importance_{v}.csv"
                imp.write_csv(OUT / ipath)
                r.outs.append(f"eda_outputs/{ipath}")
                r.nums["top5"] = ",".join(f"{a}:{b:.3f}" for a, b in imp.head(5).select("feature", "share").rows())
            del m
            gc.collect()
        save_res({"train2": info})


def stage_predict2(variants=("full", "struct_only", "no_t1q")):
    import lightgbm as lgb
    for v in variants:
        feats = S2_VARIANTS[v]
        m = lgb.Booster(model_file=str(WORK / f"s2_model_{v}.txt"))
        for tag in ("val", "valavg"):
            if (not v.startswith("full") and tag == "valavg") or not (WORK / f"s2_{tag}.parquet").exists():
                continue
            with Run(f"stage2 predict [{v}] on {tag} (val p from " +
                     ("the full stage-1 model" if tag == "val" else "the mean of the 4 fold models") + ")") as r:
                va = pl.read_parquet(WORK / f"s2_{tag}.parquet")
                q = m.predict(va.select(feats).to_numpy().astype(np.float32), num_threads=N_THREADS)
                out = WORK / f"s2pred_{v}_{tag}.parquet"
                va.select("s1_id", "rec_id", "y", "universe", "country", "sub", p1="p").with_columns(
                    p2=pl.Series(q)).write_parquet(out)
                r.nums.update(rows=va.height)
                r.outs.append(str(out.relative_to(B.ROOT)))
                del va


# ======================================================================================================================
# Evaluation
# ======================================================================================================================
def score_table(tag: str, col: str, s2file: str | None = None) -> pl.DataFrame:
    """Val (s1_id, rec_id, y, p) with p = the chosen score. col='p' -> stage-1 on all val candidates;
    col='p2' -> stage-2 score from s2file on the rescored rows + every unrescored candidate (stage-1 p < P_FLOOR) at
    p * 1e-3, which can never pass a threshold of the grid (>= 0.02)."""
    vp = pl.read_parquet(WORK / "s1_val.parquet")
    if tag == "valavg":
        vp = vp.with_columns(p=pl.mean_horizontal("p_f1", "p_f2", "p_f3", "p_f4"))
    vp = vp.select("s1_id", "rec_id", "y", "p")
    if col == "p":
        return vp
    s2 = pl.read_parquet(WORK / s2file).select("s1_id", "rec_id", "y", p="p2")
    # keep every candidate so blocking-miss / error-type buckets are comparable: unrescored rows (stage-1 p < P_FLOOR)
    # get p * 1e-3 (< 1e-6), below every threshold of the grid (>= 0.02)
    rest = vp.join(s2.select("s1_id", "rec_id"), on=["s1_id", "rec_id"], how="anti").with_columns(pl.col("p") * 1e-3)
    return pl.concat([s2, rest])


def full_eval(pairs: pl.DataFrame, label: str, truth: pl.DataFrame, e: pl.DataFrame, detail: bool = False) -> dict:
    res = tune(pairs, e, truth, label)
    out = summarize(res)
    pe = res.pop("_pe")
    if detail:
        sel = pe.select("s1_id", "t", "p", "k", "f")
        out["breakdown"] = pl.concat([
            breakdown(sel, pe.select("s1_id", "universe")).rename({"universe": "group"}),
            breakdown(sel, pe.select("s1_id", "country")).rename({"country": "group"})
        ]).with_columns(model=pl.lit(label))
        out["error_types"] = error_types(pairs, pe).with_columns(model=pl.lit(label))
        tau = {c: (res["country"][c]["tau1"], res["country"][c]["tau2"]) for c in MIX}
        out["anatomy"] = ext_anatomy(pairs, pe, tau).with_columns(model=pl.lit(label))
    return out


EVAL_MODELS = [
    ("v0 (valpred, 42 feats incl ctry_code)", None),
    ("stage1 full model (no ctry_code)", ("val", "p", None)),
    ("stage1 mean of 4 fold models", ("valavg", "p", None)),
    ("stage2 full [val p from full stage-1]", ("val", "p2", "s2pred_full_val.parquet")),
    ("stage2 full [val p = mean of fold models]", ("valavg", "p2", "s2pred_full_valavg.parquet")),
    ("stage2 full_num [val p from full stage-1]", ("val", "p2", "s2pred_full_num_val.parquet")),
    ("stage2 full_num [val p = mean of fold models]", ("valavg", "p2", "s2pred_full_num_valavg.parquet")),
    ("stage2 full_num_lr04 [val p from full stage-1]", ("val", "p2", "s2pred_full_num_lr04_val.parquet")),
    ("stage2 struct_only", ("val", "p2", "s2pred_struct_only_val.parquet")),
    ("stage2 no_t1q", ("val", "p2", "s2pred_no_t1q_val.parquet")),
]
DETAIL = ("v0 (valpred", "stage1 full model", "stage2 full [val p from full", "stage2 full_num_lr04 [val p from full")
ADOPTED = ("stage2 full_num_lr04 [val p from full stage-1]", ("val", "p2", "s2pred_full_num_lr04_val.parquet"))
BASELINE = ("stage1 full model (no ctry_code)", ("val", "p", None))


def stage_eval():
    e = ents()
    truth = truth_pairs(e.select("s1_id"))
    results = load_res().get("eval", {})
    bds, ets, ans = [], [], []
    for label, spec in EVAL_MODELS:
        if spec is not None and spec[2] is not None and not (WORK / spec[2]).exists():
            continue
        if spec is not None and spec[0] == "valavg" and "p_f1" not in pl.read_parquet_schema(WORK / "s1_val.parquet"):
            continue
        with Run(f"eval [{label}]: two-tau per country tuned on full fold 0 (exact scorer) + held-out half") as r:
            if spec is None:
                pairs = pl.read_parquet(V0 / "valpred.parquet", columns=["s1_id", "rec_id", "y", "p"])
            else:
                pairs = score_table(*spec)
            out = full_eval(pairs, label, truth, e, detail=label.startswith(DETAIL))
            out["heldout"] = heldout_half(pairs, truth, label)
            for k, acc in (("breakdown", bds), ("error_types", ets), ("anatomy", ans)):
                if k in out:
                    acc.append(out.pop(k))
            results[label] = out
            r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], US_A=out["US_A"], US_B=out["US_B"],
                          tau_US=str(out["tau_US"]), tau_India=str(out["tau_India"]),
                          heldout_applied_sub23=out["heldout"]["applied_sub23"]["mix"],
                          heldout_retuned_sub23=out["heldout"]["retuned_sub23"]["mix"])
            del pairs
            gc.collect()
        save_res({"eval": results})
    if bds:
        pl.concat(bds, how="diagonal_relaxed").write_csv(OUT / "04c_breakdown.csv")
        pl.concat(ets, how="diagonal_relaxed").write_csv(OUT / "04c_error_types.csv")
        pl.concat(ans, how="diagonal_relaxed").write_csv(OUT / "04c_ext_anatomy.csv")


# ======================================================================================================================
# Rule alternative: add candidates that are near-duplicates of the accepted top-1 (on stage-1 scores)
# ======================================================================================================================
RULES = {
    "dup": pl.col("t1_dup") == 1,
    "addr_eq&name90": (pl.col("t1_addr_eq") == 1) & (pl.col("t1_name_tset") >= 90),
    "name95&addr95": (pl.col("t1_name_tset") >= 95) & (pl.col("t1_addr_tset") >= 95),
    "name90&addr_jacc.8": (pl.col("t1_name_tset") >= 90) & (pl.col("t1_addr_jacc") >= 0.8),
}
FLOORS = (0.01, 0.05, 0.1, 0.2, 0.3)


def rule_hit(rule: pl.Expr, floor: float) -> pl.Expr:
    return (pl.col("rk") > 0) & (pl.col("p") >= floor) & rule.fill_null(False)


def rule_scores(s2: pl.DataFrame, rule: pl.Expr, floor: float) -> pl.DataFrame:
    """Boost rank>=2 candidates matching the rule (p >= floor) to just below the top-1 score, so they are predicted
    exactly when the top-1 is accepted (gate) and p_top1 >= tau2; everything else keeps the stage-1 score."""
    return s2.select("s1_id", "rec_id", "y", p=pl.when(rule_hit(rule, floor))
                     .then(pl.max_horizontal("p", pl.col("p_top1") - 1e-6)).otherwise(pl.col("p")))


def stage_rule():
    e = ents()
    truth = truth_pairs(e.select("s1_id"))
    s2 = pl.read_parquet(WORK / "s2_val.parquet",
                         columns=["s1_id", "rec_id", "y", "p", "rk", "p_top1", "t1_dup", "t1_addr_eq", "t1_name_tset",
                                  "t1_addr_tset", "t1_addr_jacc"])
    ea = ents([0, 1])
    rows = []
    with Run("rule alternative: grid of near-duplicate-of-top-1 rules x p floors on stage-1 (full model) scores; "
             "select on sub{0,1}, apply to sub{2,3} and full fold 0") as r:
        base_a = tune(s2.select("s1_id", "rec_id", "y", "p").join(ea.select("s1_id"), on="s1_id", how="semi"), ea,
                      truth, "rule base sub01")
        rows.append(dict(rule="none", floor=None, set="sub01", mix=base_a["mix_two"],
                         US=base_a["country"]["US"]["f_two"], India=base_a["country"]["India"]["f_two"],
                         n_boosted=0, boosted_true_rate=None))
        for name, expr in RULES.items():
            for fl in FLOORS:
                sc = rule_scores(s2, expr, fl)
                hit = s2.filter(rule_hit(expr, fl))
                ra = tune(sc.join(ea.select("s1_id"), on="s1_id", how="semi"), ea, truth, f"rule {name} >= {fl} sub01")
                rows.append(dict(rule=name, floor=fl, set="sub01", mix=ra["mix_two"], US=ra["country"]["US"]["f_two"],
                                 India=ra["country"]["India"]["f_two"], n_boosted=hit.height,
                                 boosted_true_rate=float(hit["y"].mean()) if hit.height else None))
        tab = pl.DataFrame(rows, infer_schema_length=None)
        tab.write_csv(OUT / "04c_rule_grid.csv")
        best = tab.filter(pl.col("rule") != "none").sort("mix", descending=True).row(0, named=True)
        sc = rule_scores(s2, RULES[best["rule"]], best["floor"])
        hh = heldout_half(sc, truth, f"rule {best['rule']} >= {best['floor']}")
        full = full_eval(sc, f"rule {best['rule']} >= {best['floor']} (full fold 0)", truth, e, detail=True)
        base_full = full_eval(s2.select("s1_id", "rec_id", "y", "p"), "stage1 full model (rule base)", truth, e)
        for k in ("breakdown", "error_types", "anatomy"):
            full.pop(k).write_csv(OUT / f"04c_rule_{k}.csv")
        save_res({"rule": dict(best=best, heldout=hh, full=full, base_full=base_full)})
        r.nums.update(best_rule=best["rule"], best_floor=best["floor"], sub01_mix=best["mix"],
                      sub01_base=base_a["mix_two"], full_mix=full["mix"], full_base=base_full["mix"],
                      full_US=full["US"], full_India=full["India"], US_A=full["US_A"], US_B=full["US_B"],
                      heldout_applied_sub23=hh["applied_sub23"]["mix"])
        r.outs += ["eda_outputs/04c_rule_grid.csv", "eda_outputs/04c_rule_breakdown.csv",
                   "eda_outputs/04c_rule_error_types.csv", "eda_outputs/04c_rule_anatomy.csv"]


def _kinds(pairs: pl.DataFrame, pe: pl.DataFrame) -> pl.DataFrame:
    x = pairs.sort(["s1_id", "p"], descending=[False, True])
    has_true = x.group_by("s1_id").agg(r=pl.col("y").sum())
    top1 = x.group_by("s1_id", maintain_order=True).first().select("s1_id", top_y="y")
    e = pe.join(has_true, on="s1_id", how="left").join(top1, on="s1_id", how="left").with_columns(
        pl.col("r").fill_null(0))
    return e.with_columns(kind=pl.when(pl.col("t") == 0).then(
        pl.when(pl.col("p") == 0).then(pl.lit("S kept empty")).otherwise(pl.lit("S given a match")))
        .when(pl.col("r") == 0).then(pl.lit("N blocking miss"))
        .when(pl.col("p") == 0).then(pl.lit("N left empty"))
        .when(pl.col("top_y") == 0).then(pl.lit("N top-1 wrong"))
        .when(pl.col("f") >= 0.999).then(pl.lit("N perfect"))
        .otherwise(pl.lit("N top-1 right, ext imperfect")))


def stage_moved():
    """Per-entity comparison of the same-candidate stage-1 baseline and the adopted stage-2 (each with its own tuned
    two-tau policy): bucket transitions, points gained/lost, F by entity size t."""
    e = ents()
    truth = truth_pairs(e.select("s1_id"))
    with Run(f"what moved: per-entity transitions [{BASELINE[0]}] -> [{ADOPTED[0]}] (full fold 0)") as r:
        per = {}
        for tag, (label, spec) in (("base", BASELINE), ("s2", ADOPTED)):
            pairs = score_table(*spec)
            res = tune(pairs, e, truth, label)
            per[tag] = _kinds(pairs, res.pop("_pe")).select("s1_id", "country", "t", "f", "kind", "p", "k")
            del pairs
        m = per["base"].join(per["s2"], on=["s1_id", "country", "t"], suffix="_s2")
        n_c = m.group_by("country").len("n_c")
        tr = (m.group_by("country", "kind", "kind_s2").agg(n=pl.len(), dF=(pl.col("f_s2") - pl.col("f")).sum())
              .join(n_c, on="country").with_columns(pts=100 * pl.col("dF") / pl.col("n_c"))
              .drop("dF", "n_c").sort("country", "pts", descending=[False, True]))
        tr.write_csv(OUT / "04c_moved_transitions.csv")
        by_t = (m.with_columns(tb=pl.col("t").clip(0, 6)).group_by("country", "tb")
                .agg(n=pl.len(), f_base=pl.col("f").mean(), f_s2=pl.col("f_s2").mean(),
                     pred_base=pl.col("p").mean(), pred_s2=pl.col("p_s2").mean(),
                     k_base=pl.col("k").mean(), k_s2=pl.col("k_s2").mean())
                .join(n_c, on="country").with_columns(
                    pts=100 * (pl.col("f_s2") - pl.col("f_base")) * pl.col("n") / pl.col("n_c")).drop("n_c")
                .sort("country", "tb"))
        by_t.write_csv(OUT / "04c_moved_by_t.csv")
        say(tr)
        say(by_t)
        for c in MIX:
            mc = m.filter(pl.col("country") == c)
            r.nums[f"{c}_entities_improved"] = int((mc["f_s2"] > mc["f"] + 1e-9).sum())
            r.nums[f"{c}_entities_worse"] = int((mc["f_s2"] < mc["f"] - 1e-9).sum())
            r.nums[f"{c}_net_pts"] = 100 * float((mc["f_s2"] - mc["f"]).mean())
        r.outs += ["eda_outputs/04c_moved_transitions.csv", "eda_outputs/04c_moved_by_t.csv"]


def stage_imp(variant: str = "full_num_lr04"):
    """Gain importance of a stage-2 model, grouped (v0 pair features / score structure / record comparisons)."""
    import lightgbm as lgb
    grp = {**{f: "v0 pair features" for f in S1_FEATURES}, **{f: "s2 score structure" for f in S2_FEATURES[:13]}}
    with Run(f"gain importance of stage-2 model [{variant}]") as r:
        m = lgb.Booster(model_file=str(WORK / f"s2_model_{variant}.txt"))
        imp = pl.DataFrame({"feature": m.feature_name(), "gain": m.feature_importance("gain")}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum(),
            group=pl.col("feature").map_elements(lambda f: grp.get(f) or (
                "s2 query/top-1 context" if f.startswith(("t1q_", "d_")) else "s2 cand vs top-1" if f.startswith("t1_")
                else "s2 cand vs confident" if (f.startswith("cf_") or f == "n_conf_oth") else "s2 other"),
                return_dtype=pl.String)).sort("gain", descending=True)
        imp.write_csv(OUT / "04c_s2_importance_adopted.csv")
        g = imp.group_by("group").agg(pl.col("share").sum()).sort("share", descending=True)
        r.nums.update(**{k: v for k, v in g.rows()}, n_trees=m.num_trees())
        r.outs.append("eda_outputs/04c_s2_importance_adopted.csv")


STAGES = {"diag": stage_diag, "moved": stage_moved, "imp": stage_imp, "oof": stage_oof, "feats": stage_feats, "feats_train": stage_feats_train,
          "feats_val": stage_feats_val, "train2": stage_train2, "predict2": stage_predict2, "eval": stage_eval, "rule": stage_rule}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True)
    ap.add_argument("--variants", default=None, help="comma list for train2/predict2 (default: full,struct_only,no_t1q)")
    a = ap.parse_args()
    for s in a.stages.split(","):
        if s in ("train2", "predict2") and a.variants:
            STAGES[s](tuple(a.variants.split(",")))
        else:
            STAGES[s]()


if __name__ == "__main__":
    main()
