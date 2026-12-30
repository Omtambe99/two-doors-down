"""BASELINE v1.1 = v1 + a learned candidate pruner that is a genuine candidate-generation stage.

Pipeline (the same code order on val and test; test runs it end to end per country):
  1. Blocking union: A1's DEFAULT_CONFIG (src/v1/candidates.py, unchanged), ALL S1 of the universe / country, ~55/S1.
  2. Blocking-time context over the FULL union (src/baseline_v1.build_context, unchanged): M5 cosines cos_name /
     cos_addr / bs for every pair, rank / gaps inside the query, q_ncand, rank / gap of the query among all queries
     that retrieved the record, relative record in-degree, method bits, M6/M4/M2 pass scores and ranks, and the
     four name-key frequencies.  These are BLOCKING OUTPUTS: they are computed once from the blocking union (label-free,
     linear group-bys) and attached to each pair; the matcher reuses them unchanged (CTX + FREQ columns).
  3. Cheap equality flags (src/v1/pruner.py, integer-code compares): hn, x_nkey_eq, street_eq, r_addr_empty,
     r_oov_flag, state, city.
  4. PRUNER (src/v1/pruner.py): LightGBM (600 x 63 leaves) on 34 blocking-time features = the 23 context columns +
     the 4 name-key frequencies + the 7 equality flags; keep the top-1 by pruner probability always,
     then pairs with probability >= thr, at most CAP=10 per S1.  -> candidate_pairs.tsv is exactly this kept set.
  5. ONLY the kept pairs get the expensive pair features (v0 pair_features + A2 KEEP_V1: rapidfuzz, list ops),
     stage 1 (LightGBM, v1's 72 features), stage 2 (A3 extension model on stage-1 p >= 0.001).
  6. Two-tau per country tuned on the full val fold 0 (exact scorer); unlabeled countries use pooled US+India tau.

Training protocol: train-role queries only (folds 1-4; v1's 400K training queries).  The pruner is cross-fitted
(4 fold models by fold id inside folds 1-4 prune the training fold they did not see; the model on all of folds 1-4
prunes fold 0 and test).  Stage 1 is retrained on the PRUNED training pairs (early stop on 5% held-out training
queries; 4 OOF fold models by fold id for stage-2 inputs); stage 2 on the pruned OOF rows.

  python -m src.baseline_v11 --mode val --stages prune_ablation,prune,rows
  python -m src.baseline_v11 --mode val --op t01 --stages train_s1,s2,evaluate      # per operating point
  python -m src.baseline_v11 --mode val --op t01 --stages checks,consistency,stress
  python -m src.baseline_v11 --mode test --op t03 --blocking fresh                  # -> output_v11/ (t03 = adopted)
Operating points: t03 (thr 0.03), t01 (0.01), t003 (0.003), all with cap 10; t05 (0.05) is a probe beyond the grid.
Report: eda_outputs/05b_v11.md.  Run log: eda_outputs/05b_v11.log.  Numbers: eda_outputs/05b_results.json.
Work files: data_cache/v1/p/.  Threads: V11_THREADS (default 16).
"""
from __future__ import annotations

import os

N_THREADS = int(os.environ.get("V11_THREADS", "16"))
for _v in ("V1B_THREADS", "V11_THREADS", "V1_THREADS"):
    os.environ[_v] = str(N_THREADS)

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.baseline_v1 as V  # noqa: E402  (imported, never edited)
from src.scorer import breakdown, per_entity_f05  # noqa: E402
from src.split import load_split, truth_pairs  # noqa: E402
from src.v1 import features as XF  # noqa: E402
from src.v1 import pruner as PR  # noqa: E402
from src.v1 import run_stage2 as RS  # noqa: E402
from src.v1 import stage2 as S2  # noqa: E402

B0 = V.B0
CACHE, OUT = V.CACHE, V.OUT
P = V.V1 / "p"
P.mkdir(parents=True, exist_ok=True)
LOG = OUT / "05b_v11.log"
RES = OUT / "05b_results.json"
OUTDIR = ROOT / "output_v11"
UNIVERSES = V.UNIVERSES
MIX = V.MIX
OPS = {"t03": 0.03, "t01": 0.01, "t003": 0.003, "t05": 0.05}   # t05: probe beyond the requested grid
CAP = PR.CAP
P_FLOOR = V.P_FLOOR
MAX_ROUNDS = 4000
L2_FEATS, L3_FEATS, T1Q_SRC, DIAG = V.L2_FEATS, V.L3_FEATS, V.T1Q_SRC, V.DIAG
say, now, rel = V.say, V.now, V.rel

# pruner configuration (fixed by the prune_ablation stage = config D; OOF on training folds only, see the report)
PRUNER_FEATS = list(PR.FEATS_V11)
PRUNER_PARAMS: dict = dict(PR.PARAMS_V11)
PRUNER_ROUNDS = PR.ROUNDS_V11
ABLATION = {
    "A_28feat_200x31": (list(PR.FEATS), {}, 200),
    "B_34feat_200x31": (list(PR.FEATS) + PR.FREQ_FEATS + PR.EXTRA_EQ, {}, 200),
    "C_28feat_600x63": (list(PR.FEATS), dict(num_leaves=63, learning_rate=0.05), 600),
    "D_34feat_600x63": (list(PR.FEATS) + PR.FREQ_FEATS + PR.EXTRA_EQ, dict(num_leaves=63, learning_rate=0.05), 600),
}
THR_GRID = (0.3, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003, 0.001)


# ---------------------------------------------------------------------------------------------------------------------
# logging: one line per run in eda_outputs/05b_v11.log (start | end | duration | what | status | numbers | out | RSS)
# ---------------------------------------------------------------------------------------------------------------------
def load_res() -> dict:
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(upd: dict):
    r = load_res()
    r.update(upd)
    RES.write_text(json.dumps(r, indent=1, default=float))


def res_set(path: list[str], value):
    r = load_res()
    d = r
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value
    RES.write_text(json.dumps(r, indent=1, default=float))


class Run:
    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def __enter__(self):
        V.MEM.start()
        V.MEM.reset()
        self.start, self.t0 = now(), time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        self.sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        line = (f"{self.start} | {now()} | {self.sec:.0f}s | {self.what} | {status} | {nums} | "
                f"out: {', '.join(self.outs) if self.outs else '-'} | peak_rss {V.MEM.run_peak:.1f}G\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status, f"{self.sec:.0f}s")
        r = load_res()
        r.setdefault("timings", {})[self.what[:100]] = dict(sec=round(self.sec, 1), peak_rss_gb=round(V.MEM.run_peak, 2),
                                                            status=status)
        RES.write_text(json.dumps(r, indent=1, default=float))
        return False


def op_dir(op: str) -> Path:
    d = P / f"op_{op}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def split_meta() -> pl.DataFrame:
    return load_split().select("s1_id", "universe", "country", "sub", "t")


# ---------------------------------------------------------------------------------------------------------------------
# pruner inputs on the cached v1 feature rows (val fold 0 + v1's 400K training queries; full union per query)
# ---------------------------------------------------------------------------------------------------------------------
def _parts(U: str) -> list[str]:
    files = sorted(str(f) for f in (V.FEAT / U).glob("part_*.parquet"))
    assert files, f"no cached feature parts for {U}"
    return files


def prune_inputs(U: str, role: str, feats: list[str]):
    """Rows of the cached parts of universe U (role 'train' = folds 1-4, 'all' = + fold 0).  The equality flags are
    recomputed with the cheap pruner code (integer codes) and checked against the cached expensive-path columns.
    Returns keys (s1_id, rec_id, fold, y), X [rows, feats], mismatch counts."""
    ctx_cols = [f for f in feats if f not in PR.ALL_EQ]
    flt = pl.col("fold") >= 1 if role == "train" else pl.lit(True)
    df = (pl.scan_parquet(_parts(U)).filter(flt)
          .select(["s1_id", "rec_id", "fold", "y"] + ctx_cols + PR.ALL_EQ).collect())
    s1, pool = B0.load_train_universe((U,))
    s1 = PR.attach_keys(s1, "train", ("s1",))
    pool = PR.attach_keys(pool, "train", ("s2", "s3"))
    codes = PR.encode(s1, pool)
    qi = df.select("s1_id").join(s1.select(pl.col("entity_id").alias("s1_id"), "q"), on="s1_id", how="left",
                                 maintain_order="left")["q"]
    ri = df.select("rec_id").join(pool.select(pl.col("entity_id").alias("rec_id"), "r"), on="rec_id", how="left",
                                  maintain_order="left")["r"]
    assert qi.null_count() == 0 and ri.null_count() == 0
    eq = PR.eq_features(qi.to_numpy().astype(np.int64), ri.to_numpy().astype(np.int64), codes)
    mism = {f: int((eq[f] != df[f].to_numpy()).sum()) for f in PR.ALL_EQ}
    X = PR.matrix(df, eq, feats)
    keys = df.select("s1_id", "rec_id", "fold", "y")
    del df, s1, pool, codes, eq
    gc.collect()
    return keys, X, mism


def load_prune_all(role: str, feats: list[str], r: Run | None = None):
    keys, Xs = [], []
    for U in UNIVERSES:
        k, X, mism = prune_inputs(U, role, feats)
        say(f"prune inputs {U} [{role}]: {k.height:,} rows, eq-flag mismatches vs cached {mism}")
        assert sum(mism.values()) == 0, f"cheap equality flags differ from the cached features in {U}: {mism}"
        if r is not None:
            r.nums[f"eq_mismatch_{U}"] = sum(mism.values())
        keys.append(k.with_columns(universe=pl.lit(U)))
        Xs.append(X)
    keys = pl.concat(keys)
    X = np.concatenate(Xs) if len(Xs) > 1 else Xs[0]
    del Xs
    gc.collect()
    return keys.join(split_meta().select("s1_id", "country"), on="s1_id", how="left", maintain_order="left"), X


def with_rank(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(rk_pp=PR.rank_in_query(df))


def frontier(df: pl.DataFrame, ents: pl.DataFrame, truth: pl.DataFrame, label: str, l3=None, tau=None,
             thrs=THR_GRID, caps=(CAP,)) -> list[dict]:
    """df: s1_id, rec_id, y, pp, rk_pp (full union rows of the entities in ents).  Per thr: candidates/S1, pair recall,
    F0.5 ceiling (exact scorer) per country and mix; with l3/tau: v1's final scores RESTRICTED to the kept set, v1
    thresholds (the cheap 'restriction' approximation)."""
    rows = []
    tr_c = truth.join(ents.select("s1_id", "country"), on="s1_id")
    for cap in caps:
        for thr in thrs:
            kept = df.filter(PR.keep_expr(thr, cap)).select("s1_id", "rec_id", "y")
            res = dict(set=label, thr=thr, cap=cap, cands_per_s1=kept.height / ents.height)
            ce = per_entity_f05(kept.filter(pl.col("y") == 1), truth, ents.select("s1_id")).join(ents, on="s1_id")
            if l3 is not None:
                sc = l3.join(kept.select("s1_id", "rec_id"), on=["s1_id", "rec_id"], how="semi")
                pred = pl.concat([B0.apply_policy(sc.filter(pl.col("country") == c), *tau[c]) for c in MIX])
                pe = per_entity_f05(pred, truth, ents.select("s1_id")).join(ents, on="s1_id")
            for c in MIX:
                ec = ents.filter(pl.col("country") == c)
                kc = kept.join(ec.select("s1_id"), on="s1_id", how="semi")
                res[f"cands_{c}"] = kc.height / ec.height
                res[f"pair_recall_{c}"] = int(kc["y"].sum()) / tr_c.filter(pl.col("country") == c).height
                res[f"ceil_{c}"] = float(ce.filter(pl.col("country") == c)["f"].mean())
                if l3 is not None:
                    res[f"Frestr_{c}"] = float(pe.filter(pl.col("country") == c)["f"].mean())
            res["ceil_mix"] = sum(MIX[c] * res[f"ceil_{c}"] for c in MIX)
            if l3 is not None:
                res["Frestr_mix"] = sum(MIX[c] * res[f"Frestr_{c}"] for c in MIX)
            rows.append(res)
            say(f"  {label} thr={thr} cap={cap}: {res['cands_per_s1']:.2f}/S1 ceil {res['ceil_mix']:.5f}"
                + (f" restr {res['Frestr_mix']:.5f}" if l3 is not None else ""))
    return rows


def train_ents(keys: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    ids = keys.select("s1_id").unique()
    ents = split_meta().join(ids, on="s1_id", how="semi").select("s1_id", "universe", "country", "t")
    return ents, truth_pairs(ents.select("s1_id"))


# ---------------------------------------------------------------------------------------------------------------------
# val stage: pruner ablation (OOF on the training folds only; nothing on fold 0)
# ---------------------------------------------------------------------------------------------------------------------
def stage_prune_ablation():
    feats_all = list(dict.fromkeys(f for v in ABLATION.values() for f in v[0]))
    with Run("pruner ablation: 4 configs x 4-fold cross-fit OOF on the 400K training queries (folds 1-4); "
             "OOF candidates/S1 vs F0.5 ceiling (exact scorer)") as r:
        keys, X = load_prune_all("train", feats_all, r)
        ents, truth = train_ents(keys)
        y, fold = keys["y"].to_numpy(), keys["fold"].to_numpy()
        rows = []
        for name, (feats, params, rounds) in ABLATION.items():
            t0 = time.time()
            idx = [feats_all.index(f) for f in feats]
            Xf = np.ascontiguousarray(X[:, idx])
            pp, _, _ = PR.crossfit(Xf, y, fold, feats, rounds, params, save_dir=None, log=say)
            del Xf
            gc.collect()
            df = with_rank(keys.select("s1_id", "rec_id", "y").with_columns(pp=pl.Series(pp)))
            fr = frontier(df, ents, truth, f"OOF train {name}")
            for x in fr:
                x.update(config=name, n_feats=len(feats), rounds=rounds, sec=round(time.time() - t0))
            rows += fr
            r.nums[f"{name}_ceil@thr0.01"] = [x for x in fr if x["thr"] == 0.01][0]["ceil_mix"]
            r.nums[f"{name}_cands@thr0.01"] = [x for x in fr if x["thr"] == 0.01][0]["cands_per_s1"]
            del df, pp
            gc.collect()
        tab = pl.DataFrame(rows)
        tab.write_csv(OUT / "05b_pruner_ablation.csv")
        r.outs.append("eda_outputs/05b_pruner_ablation.csv")
        save_res({"pruner_ablation": rows})


# ---------------------------------------------------------------------------------------------------------------------
# val stage: the pruner (cross-fitted), pp for every cached row, frontier on fold 0
# ---------------------------------------------------------------------------------------------------------------------
def v1_l3_scores() -> pl.DataFrame:
    e = V.val_ents()
    return V.level_pairs("L3").join(e.select("s1_id", "country"), on="s1_id")


def v1_tau() -> dict:
    lad = json.loads((OUT / "04d_results.json").read_text())["ladder"]["L3"]
    return {"US": tuple(lad["tau_US"]), "India": tuple(lad["tau_India"])}


def stage_prune():
    with Run(f"pruner: {len(PRUNER_FEATS)} blocking-time features, {PRUNER_ROUNDS} trees, cross-fit (4 fold models "
             f"by fold id inside folds 1-4 + full model on folds 1-4) on v1's 400K training queries; pp for every "
             f"cached row (train = OOF, val = full model)") as r:
        keys, X = load_prune_all("all", PRUNER_FEATS, r)
        fold, y = keys["fold"].to_numpy(), keys["y"].to_numpy()
        t0 = time.time()
        pp, full, _ = PR.crossfit(X, y, fold, PRUNER_FEATS, PRUNER_ROUNDS, PRUNER_PARAMS, save_dir=P, tag="pruner",
                                  log=say)
        va = fold == 0
        pp[va] = PR.predict(full, X[va])
        assert not np.isnan(pp).any()
        r.nums.update(rows=keys.height, train_rows=int((~va).sum()), val_rows=int(va.sum()),
                      fit_predict_s=round(time.time() - t0))
        del X
        gc.collect()
        imp = pl.DataFrame({"feature": PRUNER_FEATS, "gain": full.feature_importance("gain")}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        imp.write_csv(OUT / "05b_pruner_importance.csv")
        df = with_rank(keys.select("s1_id", "rec_id", "fold", "y", "universe").with_columns(pp=pl.Series(pp)))
        for U in UNIVERSES:
            path = P / f"pp_{U}.parquet"
            df.filter(pl.col("universe") == U).drop("universe").write_parquet(path)
            r.outs.append(rel(path))
        r.outs += [rel(P / "pruner_full.txt"), "data_cache/v1/p/pruner_fold{1-4}.txt",
                   "eda_outputs/05b_pruner_importance.csv"]
        # frontiers: OOF on training queries; fold 0 ceiling + restriction of v1's final scores (v1 thresholds)
        tr = df.filter(pl.col("fold") >= 1)
        ents_tr, truth_tr = train_ents(tr)
        rows = frontier(tr, ents_tr, truth_tr, "train OOF (cross-fitted pruner)")
        e = V.val_ents()
        truth = truth_pairs(e.select("s1_id"))
        vdf = df.filter(pl.col("fold") == 0)
        assert vdf["s1_id"].n_unique() == e.height
        rows += frontier(vdf, e, truth, "val fold 0 (full pruner), restriction of v1 L3 scores", l3=v1_l3_scores(),
                         tau=v1_tau())
        tab = pl.DataFrame(rows)
        tab.write_csv(OUT / "05b_pruner_frontier.csv")
        save_res({"pruner_frontier": rows, "pruner": dict(feats=PRUNER_FEATS, params=dict(PR.PARAMS, **PRUNER_PARAMS),
                                                          rounds=PRUNER_ROUNDS, cap=CAP)})
        r.outs.append("eda_outputs/05b_pruner_frontier.csv")
        for x in rows:
            if x["thr"] in OPS.values() and x["set"].startswith("val"):
                r.nums[f"val_thr{x['thr']}"] = f"{x['cands_per_s1']:.2f}/S1 ceil {x['ceil_mix']:.5f} " \
                                               f"restr {x['Frestr_mix']:.5f}"


# ---------------------------------------------------------------------------------------------------------------------
# val stage: kept rows (loosest operating point) with every matcher column, from the cached v1 parts
# ---------------------------------------------------------------------------------------------------------------------
ROW_COLS = list(dict.fromkeys(["s1_id", "rec_id", "fold", "y"] + L2_FEATS + T1Q_SRC + DIAG))


def stage_rows():
    thr_min = min(OPS.values())
    with Run(f"kept rows: pruner keep rule at the loosest operating point (thr {thr_min}, cap {CAP}) -> matcher "
             f"columns of the kept pairs (cached v1 pair features are identical: they do not depend on pruning)") as r:
        for U in UNIVERSES:
            pp = pl.read_parquet(P / f"pp_{U}.parquet").filter(PR.keep_expr(thr_min, CAP)).select(
                "s1_id", "rec_id", "pp", "rk_pp")
            x = (pl.scan_parquet(_parts(U)).select(ROW_COLS).join(pp.lazy(), on=["s1_id", "rec_id"], how="inner")
                 .collect())
            assert x.height == pp.height
            path = P / f"rows_{U}.parquet"
            x.write_parquet(path)
            r.nums[f"{U}_rows"] = x.height
            r.outs.append(rel(path))
            del x, pp
            gc.collect()


def load_op_rows(op: str, role: str, cols: list[str]) -> pl.DataFrame:
    thr = OPS[op]
    flt = (pl.col("fold") == 0) if role == "val" else (pl.col("fold") >= 1)
    cols = list(dict.fromkeys(["s1_id", "rec_id", "y", "fold"] + cols))
    out = [pl.scan_parquet(P / f"rows_{U}.parquet").filter(flt & PR.keep_expr(thr, CAP)).select(cols).collect()
           for U in UNIVERSES]
    df = pl.concat(out, how="vertical_relaxed")
    return df.join(split_meta(), on="s1_id", how="left", maintain_order="left")


# ---------------------------------------------------------------------------------------------------------------------
# val stage: stage 1 retrained on the pruned training pairs (+ 4 OOF fold models), val predictions
# ---------------------------------------------------------------------------------------------------------------------
def stage_train_s1(op: str):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    d = op_dir(op)
    params = V.lgb_params()
    with Run(f"[{op}] stage-1: v1 params, {len(L2_FEATS)} features, on the PRUNED training pairs (thr {OPS[op]}, "
             f"cap {CAP}; cross-fitted pruner), early stop on 5% held-out training queries + 4 OOF fold models") as r:
        tr = load_op_rows(op, "train", L2_FEATS)
        X = V.to_matrix(tr, L2_FEATS)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        r.nums.update(rows=X.shape[0], queries=tr["s1_id"].n_unique(), pos=int(y.sum()), pos_rate=float(y.mean()),
                      holdout_rows=int(ho.sum()))
        full = lgb.Dataset(X, y, feature_name=L2_FEATS, free_raw_data=False, params=params).construct()
        t1 = time.time()
        m = lgb.train(params, full.subset(np.flatnonzero(~ho).astype(np.int32)), MAX_ROUNDS,
                      valid_sets=[full.subset(np.flatnonzero(ho).astype(np.int32))],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        best = m.best_iteration or MAX_ROUNDS
        m.save_model(str(d / "s1_full.txt"))
        r.nums.update(best_iter=best, train_s=round(time.time() - t1),
                      holdout_logloss=float(m.best_score["valid_0"]["binary_logloss"]))
        pl.DataFrame({"feature": L2_FEATS, "gain": m.feature_importance("gain", iteration=best)}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True).write_csv(
            OUT / f"05b_importance_s1_{op}.csv")
        p = np.full(X.shape[0], np.nan, np.float32)
        for k in (1, 2, 3, 4):
            t1 = time.time()
            mk = lgb.train(params, full.subset(np.flatnonzero(fold != k).astype(np.int32)), best)
            mk.save_model(str(d / f"s1_fold{k}.txt"))
            te = fold == k
            p[te] = V.predict_np(mk, X[te])
            r.nums[f"oof_auc_f{k}"] = float(roc_auc_score(y[te], p[te]))
            say(f"[{op}] fold {k}: {time.time() - t1:.0f}s auc {r.nums[f'oof_auc_f{k}']:.5f}")
        assert not np.isnan(p).any()
        tr.select("s1_id", "rec_id", "y", "fold", "universe", "country", "sub").with_columns(
            p=pl.Series(p)).write_parquet(d / "oof.parquet")
        del full, X, tr
        gc.collect()
        va = load_op_rows(op, "val", L2_FEATS)
        pv = V.predict_np(m, V.to_matrix(va, L2_FEATS))
        va.select("s1_id", "rec_id", "y", "universe", "country", "sub", "t").with_columns(p=pl.Series(pv)).write_parquet(
            d / "valpred.parquet")
        r.nums.update(val_rows=va.height, val_entities=va["s1_id"].n_unique())
        r.outs += [rel(d / "s1_full.txt"), rel(d) + "/s1_fold{1-4}.txt", rel(d / "oof.parquet"),
                   rel(d / "valpred.parquet"), f"eda_outputs/05b_importance_s1_{op}.csv"]
        res_set(["ops", op, "stage1"], dict(r.nums))


# ---------------------------------------------------------------------------------------------------------------------
# val stage: stage 2 on the pruned rows
# ---------------------------------------------------------------------------------------------------------------------
def _rows_for(keys: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    cols = list(dict.fromkeys(["s1_id", "rec_id"] + cols))
    out = []
    for U in UNIVERSES:
        k = keys.filter(pl.col("universe") == U)
        x = pl.scan_parquet(P / f"rows_{U}.parquet").select(cols).join(
            k.select("s1_id", "rec_id").lazy(), on=["s1_id", "rec_id"], how="semi").collect()
        out.append(k.join(x, on=["s1_id", "rec_id"], how="left"))
    return pl.concat(out, how="vertical_relaxed")


def stage_s2(op: str):
    d = op_dir(op)
    for tag, src in (("train", "oof.parquet"), ("val", "valpred.parquet")):
        with Run(f"[{op}] stage-2 features [{tag}]: stage-1 p ({'OOF' if tag == 'train' else 'full model'}) >= "
                 f"{P_FLOOR} among the kept pairs") as r:
            k = pl.read_parquet(d / src)
            n0, pos0 = k.height, int(k["y"].sum())
            k = k.filter(pl.col("p") >= P_FLOOR).select([c for c in ("s1_id", "rec_id", "y", "universe", "country",
                                                                     "sub", "fold", "p") if c in k.columns])
            x = _rows_for(k, L2_FEATS + T1Q_SRC)
            recs = V.load_recs("train", x["rec_id"])
            f = S2.s2_features(V.s2_input(x), recs)
            del x, recs
            f.write_parquet(d / f"s2_{tag}.parquet")
            r.nums.update(rows_in=n0, rows_rescored=f.height, pos_in=pos0, pos_rescored=int(f["y"].sum()))
            r.outs.append(rel(d / f"s2_{tag}.parquet"))
            del f
            gc.collect()
    with Run(f"[{op}] stage-2 train: {len(L3_FEATS)} features, lr 0.04, early stop on 10% held-out training "
             f"queries, refit on all at 1.1x") as r:
        tr = pl.read_parquet(d / "s2_train.parquet")
        m, best = RS.train_s2(tr, L3_FEATS, params={"learning_rate": 0.04, "num_threads": N_THREADS},
                              max_rounds=MAX_ROUNDS)
        m.save_model(str(d / "s2_model.txt"))
        r.nums.update(rows=tr.height, pos=int(tr["y"].sum()), best_iter=best, trees=m.num_trees())
        del tr
        va = pl.read_parquet(d / "s2_val.parquet")
        p2 = V.predict_np(m, V.to_matrix(va, L3_FEATS))
        va.select("s1_id", "rec_id", "y", "universe", "country", "sub", p1="p").with_columns(
            p2=pl.Series(p2)).write_parquet(d / "s2pred_val.parquet")
        r.outs += [rel(d / "s2_model.txt"), rel(d / "s2pred_val.parquet")]
        res_set(["ops", op, "stage2"], dict(r.nums))


def op_scores(op: str) -> pl.DataFrame:
    """Final val score of every KEPT pair: stage-2 p2 where rescored, stage-1 p * 1e-3 elsewhere (as v1)."""
    d = op_dir(op)
    vp = pl.read_parquet(d / "valpred.parquet", columns=["s1_id", "rec_id", "y", "p"])
    return V.l3_scores(vp, pl.read_parquet(d / "s2pred_val.parquet"))


# ---------------------------------------------------------------------------------------------------------------------
# val stage: evaluation (exact scorer)
# ---------------------------------------------------------------------------------------------------------------------
def stage_evaluate(op: str):
    e = V.val_ents()
    truth = truth_pairs(e.select("s1_id"))
    with Run(f"[{op}] evaluate v1.1: two-tau per country on full fold 0 (exact scorer) + held-out half") as r:
        pairs = op_scores(op).join(e.select("s1_id"), on="s1_id", how="semi")
        assert pairs["s1_id"].n_unique() == e.height, "an entity has no kept candidate"
        out = RS.full_eval(pairs, f"v1.1 {op}", truth, e, detail=True)
        out["heldout"] = RS.heldout_half(pairs, truth, f"v1.1 {op}")
        pe_c = per_entity_f05(pairs.filter(pl.col("y") == 1), truth, e.select("s1_id")).join(
            e.select("s1_id", "universe", "country"), on="s1_id")
        ceil = {c: float(pe_c.filter(pl.col("country") == c)["f"].mean()) for c in MIX}
        out["ceiling"] = dict(ceil, mix=sum(MIX[c] * ceil[c] for c in MIX))
        pc = pairs.join(e.select("s1_id", "universe", "country"), on="s1_id")
        out["cands_per_s1"] = {"all": pairs.height / e.height,
                               **{c: pc.filter(pl.col("country") == c).height / e.filter(pl.col("country") == c).height
                                  for c in MIX},
                               **{U: pc.filter(pl.col("universe") == U).height / e.filter(pl.col("universe") == U).height
                                  for U in UNIVERSES}}
        out["cands_max"] = int(pairs.group_by("s1_id").len()["len"].max())
        # stage-1 only (L2-equivalent rung) on the same kept set
        vp = pl.read_parquet(op_dir(op) / "valpred.parquet", columns=["s1_id", "rec_id", "y", "p"])
        s1only = RS.full_eval(vp, f"v1.1 {op} stage-1 only", truth, e, detail=False)
        out["stage1_only"] = {k: s1only[k] for k in ("mix", "US", "India", "US_A", "US_B", "tau_US", "tau_India")}
        for k, name in (("breakdown", "breakdown"), ("error_types", "error_types"), ("anatomy", "ext_anatomy")):
            out.pop(k).write_csv(OUT / f"05b_{name}_{op}.csv")
            r.outs.append(f"eda_outputs/05b_{name}_{op}.csv")
        res_set(["ops", op, "eval"], out)
        r.nums.update(cands=out["cands_per_s1"]["all"], mix=out["mix"], US=out["US"], India=out["India"],
                      US_A=out["US_A"], US_B=out["US_B"], tau_US=str(out["tau_US"]), tau_India=str(out["tau_India"]),
                      pooled=str((out["pooled"]["tau1"], out["pooled"]["tau2"])), ceiling_mix=out["ceiling"]["mix"],
                      heldout_applied_sub23=out["heldout"]["applied_sub23"]["mix"],
                      heldout_retuned_sub23=out["heldout"]["retuned_sub23"]["mix"],
                      stage1_only_mix=out["stage1_only"]["mix"])


def op_policy(op: str) -> dict:
    ev = load_res()["ops"][op]["eval"]
    return {"US": tuple(ev["tau_US"]), "India": tuple(ev["tau_India"]),
            "pooled": (ev["pooled"]["tau1"], ev["pooled"]["tau2"])}


# ---------------------------------------------------------------------------------------------------------------------
# val stage: checks (US_A vs US_B, loss buckets vs v1, decoys, val profiles)
# ---------------------------------------------------------------------------------------------------------------------
def stage_checks(op: str):
    e = V.val_ents()
    truth = truth_pairs(e.select("s1_id"))
    pol, pol1 = op_policy(op), V.final_policy()
    res = {}
    with Run(f"[{op}] checks on val: loss buckets and per-entity changes vs v1, decoy acceptance (03_decoy_check "
             f"logic) v1.1 vs v1, val prediction profiles + France-style diagnostics") as r:
        l11 = op_scores(op).join(e.select("s1_id", "country", "universe"), on="s1_id")
        l1 = V.level_pairs("L3").join(e.select("s1_id", "country", "universe"), on="s1_id")
        preds = {lv: pl.concat([B0.apply_policy(x.filter(pl.col("country") == c), *pp[c]) for c in MIX])
                 for lv, x, pp in (("v11", l11, pol), ("v1", l1, pol1))}
        # per-entity: v1 vs v1.1, split by whether the pruner removed a true pair that v1's blocking had
        pe = {lv: per_entity_f05(pr, truth, e.select("s1_id")).select("s1_id", pl.col("f").alias(f"f_{lv}"))
              for lv, pr in preds.items()}
        lost = (l1.filter(pl.col("y") == 1).select("s1_id", "rec_id")
                .join(l11.select("s1_id", "rec_id"), on=["s1_id", "rec_id"], how="anti"))
        lost_e = lost.group_by("s1_id").len("lost_true")
        cmp = (e.select("s1_id", "country").join(pe["v1"], on="s1_id").join(pe["v11"], on="s1_id")
               .join(lost_e, on="s1_id", how="left").with_columns(pl.col("lost_true").fill_null(0),
                                                                  d=pl.col("f_v11") - pl.col("f_v1")))
        per = {}
        for c in MIX:
            x = cmp.filter(pl.col("country") == c)
            n = x.height
            per[c] = dict(n=n, true_pairs_pruned=int(x["lost_true"].sum()),
                          entities_with_pruned_true=int((x["lost_true"] > 0).sum()),
                          pts_on_entities_with_pruned_true=100 * float(x.filter(pl.col("lost_true") > 0)["d"].sum()) / n,
                          pts_on_other_entities=100 * float(x.filter(pl.col("lost_true") == 0)["d"].sum()) / n,
                          pts_total=100 * float(x["d"].sum()) / n,
                          entities_better=int((x["d"] > 1e-12).sum()), entities_worse=int((x["d"] < -1e-12).sum()))
            r.nums[f"{c}_pruned_true_pairs"] = per[c]["true_pairs_pruned"]
            r.nums[f"{c}_pts_pruned_ents"] = per[c]["pts_on_entities_with_pruned_true"]
        res["vs_v1_per_entity"] = per
        # label-free agreement v1 -> v1.1 (same statistic as on test, for the val-vs-test comparison)
        agr = {}
        zz = (preds["v1"].join(l11.select("s1_id", "rec_id", "country").with_columns(cand=pl.lit(True)),
                               on=["s1_id", "rec_id"], how="left")
              .join(preds["v11"].with_columns(pred=pl.lit(True)), on=["s1_id", "rec_id"], how="left")
              .with_columns(pl.col("cand", "pred").fill_null(False))
              .join(e.select("s1_id", pl.col("country").alias("ctry")), on="s1_id"))
        for c in MIX:
            z = zz.filter(pl.col("ctry") == c)
            agr[c] = {"v1_preds_in_v11_candidates": float(z["cand"].mean()),
                      "v1_preds_still_predicted": float(z["pred"].mean())}
        res["agreement_v1"] = agr
        # loss buckets: v1.1 error types vs v1's L3 rows (04d_error_types.csv)
        et11 = pl.read_csv(OUT / f"05b_error_types_{op}.csv")
        et1 = pl.read_csv(OUT / "04d_error_types.csv").filter(pl.col("model").str.starts_with("L3"))
        bk = (et1.select("country", "kind", share_v1="share", pts_v1="lost_points")
              .join(et11.select("country", "kind", share_v11="share", pts_v11="lost_points"), on=["country", "kind"],
                    how="full", coalesce=True).sort("country", "kind"))
        bk.write_csv(OUT / f"05b_loss_buckets_vs_v1_{op}.csv")
        res["loss_buckets"] = bk.to_dicts()
        r.outs.append(f"eda_outputs/05b_loss_buckets_vs_v1_{op}.csv")
        # decoys: same-name, same-street-word, +K house number (03_decoy_check.decoys) among val S1
        D = V._decoy_module()
        tr1 = D.keyed(CACHE / "norm_train_s1.parquet")
        trp = pl.concat([D.keyed(CACHE / "norm_train_s2.parquet"), D.keyed(CACHE / "norm_train_s3.parquet")])
        from src.split import record_universe
        ru = record_universe().select("rec_id", "owner_s1", "in_US_A", "in_US_B", "in_IN")
        dec = []
        for U in UNIVERSES:
            s1u = tr1.join(e.filter(pl.col("universe") == U).select(pl.col("s1_id").alias("entity_id")),
                           on="entity_id", how="semi")
            pu = trp.join(ru.filter(pl.col(f"in_{U}")).select(pl.col("rec_id").alias("entity_id")), on="entity_id",
                          how="semi")
            dec.append(D.decoys(s1u, pu))
        dec = (pl.concat(dec).join(ru.select("rec_id", "owner_s1"), on="rec_id", how="left")
               .with_columns(true=(pl.col("owner_s1") == pl.col("s1_id")).fill_null(False))
               .join(e.select("s1_id", "country"), on="s1_id"))
        dres = {}
        for lv, pr in preds.items():
            cand = (l11 if lv == "v11" else l1).select("s1_id", "rec_id").with_columns(cand=pl.lit(True))
            z = (dec.join(pr.with_columns(pred=pl.lit(True)), on=["s1_id", "rec_id"], how="left")
                 .join(cand, on=["s1_id", "rec_id"], how="left").with_columns(pl.col("pred", "cand").fill_null(False)))
            for c in MIX:
                zc = z.filter(pl.col("country") == c)
                neg = zc.filter(~pl.col("true"))
                hard = neg.filter(pl.col("d").is_in(D.K_HARD))
                tru = zc.filter(pl.col("true"))
                dres[f"{lv}_{c}"] = {"neg_decoys": neg.height, "neg_in_candidates": float(neg["cand"].mean()),
                                     "neg_predicted_rate": float(neg["pred"].mean()),
                                     "hard_neg_predicted_rate": float(hard["pred"].mean()) if hard.height else None,
                                     "true_plusK": tru.height, "true_plusK_in_candidates": float(tru["cand"].mean()),
                                     "true_plusK_predicted_rate": float(tru["pred"].mean())}
                r.nums[f"{lv}_{c}_neg_decoy_pred"] = dres[f"{lv}_{c}"]["neg_predicted_rate"]
                r.nums[f"{lv}_{c}_true_plusK_pred"] = dres[f"{lv}_{c}"]["true_plusK_predicted_rate"]
        res["decoys_val"] = dres
        # val profiles + diagnostics per country and universe
        diag = _rows_for(preds["v11"].join(e.select("s1_id", "universe"), on="s1_id"), DIAG).drop("universe")
        prof = {}
        for c in MIX:
            ec = e.filter(pl.col("country") == c)
            groups = [(c, ec)] + [(U, ec.filter(pl.col("universe") == U)) for U in
                                  (("US_A", "US_B") if c == "US" else ("IN",))]
            for g, eg in groups:
                sc = l11.join(eg.select("s1_id"), on="s1_id", how="semi")
                pr = preds["v11"].join(eg.select("s1_id"), on="s1_id", how="semi")
                prof[g] = V.profile(sc.select("s1_id", "p"), pr, eg.height)
                prof[g].update(V.diag_rates(pr.join(diag, on=["s1_id", "rec_id"], how="left")),
                               cands_per_entity=sc.height / eg.height)
        res["val_profiles"] = prof
        res_set(["ops", op, "checks"], res)
        r.outs.append("eda_outputs/05b_results.json[ops.%s.checks]" % op)


# ---------------------------------------------------------------------------------------------------------------------
# the production scoring path (used on test, and on a val universe by the consistency stage)
# ---------------------------------------------------------------------------------------------------------------------
def prune_context(c: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame, pruner, thr: float, tm: dict) -> pl.DataFrame:
    """c: build_context rows (q, r, ...) of ALL candidate pairs.  Adds pp / rk_pp and returns only the kept rows."""
    t0 = time.time()
    codes = PR.encode(s1, pool)
    qi, ri = c["q"].to_numpy().astype(np.int64), c["r"].to_numpy().astype(np.int64)
    eq = PR.eq_features(qi, ri, codes, [f for f in PRUNER_FEATS if f in PR.ALL_EQ])
    X = PR.matrix(c, eq, PRUNER_FEATS)
    tm["cheap_eq_s"] = tm.get("cheap_eq_s", 0) + time.time() - t0
    t0 = time.time()
    pp = PR.predict(pruner, X)
    del X, eq
    tm["pruner_predict_s"] = tm.get("pruner_predict_s", 0) + time.time() - t0
    t0 = time.time()
    # rank by pp inside the query, ties by rec_id (= pool entity_id): identical rule to the val path
    rid = pool["entity_id"].gather(c["r"])
    k = pl.DataFrame({"q": c["q"], "pp": pp, "rec_id": rid})
    rk = PR.rank_in_query(k, qcol="q")
    c = c.with_columns(pp=pl.Series(pp), rk_pp=rk).filter(PR.keep_expr(thr, CAP))
    tm["keep_rule_s"] = tm.get("keep_rule_s", 0) + time.time() - t0
    return c


def score_kept(kc: pl.DataFrame, s1, pool, xs1, xpool, recs, m1, m2, tm: dict, chunk_q=60_000,
               keep_y=False) -> pl.DataFrame:
    """= baseline_v1.score_pairs on the kept rows only, with a timing split: expensive pair features, stage 1,
    stage-2 features, stage 2."""
    outs = []
    for i, cc in enumerate(V.query_chunks(kc, chunk_q)):
        t0 = time.time()
        F = V.featurize(cc, s1, pool, xs1, xpool)
        t1 = time.time()
        F = F.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(F, L2_FEATS)), dtype=pl.Float64))
        t2 = time.time()
        x = V.s2_input(F.filter(pl.col("p") >= P_FLOOR))
        f2 = S2.s2_features(x, recs)
        del x
        t3 = time.time()
        f2 = f2.select("s1_id", "rec_id", p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, L3_FEATS))))
        t4 = time.time()
        o = (F.select("s1_id", "rec_id", *(["y"] if keep_y else []), pl.col("p").alias("p1"), *DIAG)
             .with_columns(pp=cc["pp"], rk_pp=cc["rk_pp"])
             .join(f2, on=["s1_id", "rec_id"], how="left", maintain_order="left")
             .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3)))
        outs.append(o)
        for k, v in (("pair_features_s", t1 - t0), ("stage1_s", t2 - t1), ("s2_features_s", t3 - t2),
                     ("stage2_s", t4 - t3)):
            tm[k] = tm.get(k, 0) + v
        say(f"  scored chunk {i}: {F.height:,} kept pairs ({f2.height:,} rescored) {time.time() - t0:.0f}s")
        del F, f2, o
        gc.collect()
    return pl.concat(outs)


def _models(op: str):
    import lightgbm as lgb
    d = op_dir(op)
    return (lgb.Booster(model_file=str(P / "pruner_full.txt")), lgb.Booster(model_file=str(d / "s1_full.txt")),
            lgb.Booster(model_file=str(d / "s2_model.txt")))


def stage_consistency(op: str, universes=("US_A",)):
    """Runs the production (test) code path on a val universe: A1 candidates of ALL S1 -> build_context over all
    pairs -> cheap flags -> full pruner -> keep -> expensive features for kept pairs of the fold-0 queries -> stage 1
    -> stage 2; compares the kept set and the final scores with the val pipeline (cached features + pp files)."""
    pr_m, m1, m2 = _models(op)
    thr = OPS[op]
    ref = op_scores(op)
    for U in universes:
        with Run(f"[{op}] consistency {U}: production scoring path on the val universe vs the val pipeline") as r:
            tm = {}
            s1, pool = V.frames_train(U)
            s1 = PR.attach_keys(s1, "train", ("s1",))
            pool = PR.attach_keys(pool, "train", ("s2", "s3"))
            cand = pl.read_parquet(V.V1 / f"cand_{U}.parquet")
            t0 = time.time()
            c = V.build_context(cand, s1, pool)
            tm["context_s"] = time.time() - t0
            del cand
            e = V.val_ents().filter(pl.col("universe") == U)
            valq = (s1.select(pl.col("q").cast(pl.Int32), pl.col("entity_id").alias("s1_id"))
                    .join(e.select("s1_id"), on="s1_id", how="semi").select("q"))
            c = c.join(valq, on="q", how="semi").sort("q", "r")
            kc = prune_context(c, s1, pool, pr_m, thr, tm)
            del c
            xs1, xpool = XF.prepare(*XF.load_universe_frames(U))
            recs = V.load_recs("train", pool["entity_id"].gather(kc["r"]))
            out = score_kept(kc, s1, pool, xs1, xpool, recs, m1, m2, tm, keep_y=True)
            rf = ref.join(e.select("s1_id"), on="s1_id", how="semi")
            j = out.select("s1_id", "rec_id", "p").join(rf.select("s1_id", "rec_id", p_ref="p"), on=["s1_id", "rec_id"],
                                                         how="full", coalesce=True)
            r.nums.update(kept_prod=out.height, kept_valpipe=rf.height,
                          only_prod=int(j["p_ref"].is_null().sum()), only_valpipe=int(j["p"].is_null().sum()),
                          p_maxabsdiff=float((j["p"] - j["p_ref"]).abs().max()),
                          rescored_s2=int(out["p2"].is_not_null().sum()),
                          **{k: round(v, 1) for k, v in tm.items()})
            res_set(["ops", op, "consistency", U], dict(r.nums))
            del out, kc, s1, pool, xs1, xpool, recs
            gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
# India density stress (as baseline_v1.stage_stress, for the v1.1 production path)
# ---------------------------------------------------------------------------------------------------------------------
def stage_stress(op: str):
    """ALL 883K IN S1 re-blocked (A1 DEFAULT_CONFIG) against the IN pool + the SAME random 21% of test-India S2/S3
    records as v1's / v0's stress tests (data_cache/v1/b/stress_added_ids.parquet; unlabeled, certainly not matches
    of any train S1) -> test-India records per S1 and unowned share.  Then the production path (context over all
    queries -> pruner -> expensive features for kept pairs -> stage 1 -> stage 2) for the val IN queries, scored at
    the val-tuned India thresholds.  Natural reference = the same op on the natural IN pool."""
    from src.v1 import candidates as C
    pr_m, m1, m2 = _models(op)
    thr, pol = OPS[op], op_policy(op)
    e = V.val_ents().filter(pl.col("country") == "India")
    truth = truth_pairs(e.select("s1_id"))
    add_ids = pl.read_parquet(V.WORK / "stress_added_ids.parquet")
    cpath, spath = P / "stress_cand_IN.parquet", op_dir(op) / "stress_scores_IN.parquet"
    with Run(f"[{op}] density stress: ALL IN S1 re-blocked against IN pool + the same 21% of test-India records as "
             f"v1/v0, production path for the val IN queries") as r:
        tm, info = {}, {}
        if not cpath.exists():
            t0 = time.time()
            q_all, p_nat = C.train_frames("IN")
            _, p_te = C.test_frames("India")
            p_aug = C._index(pl.concat([p_nat.drop("r"), p_te.join(add_ids, on="entity_id", how="semi").drop("r")]),
                             "r")
            info.update(n_s1=q_all.height, pool_aug=p_aug.height, records_per_s1=p_aug.height / q_all.height)
            del p_nat, p_te
            cand, st = C.make_candidates(q_all, p_aug, tag="v11_stress_IN", max_q=C.MAX_Q["India"])
            cand = C._finish(cand, q_all, p_aug).drop("q", "r")
            cand.write_parquet(cpath)
            tm["blocking_s"] = time.time() - t0
            info["hub_threshold"] = st["hub_threshold"]
            del q_all, p_aug, cand
            gc.collect()
        cand = pl.read_parquet(cpath)
        info["pairs_all"] = cand.height
        s1, pool = V.frames_train("IN")
        _, tpool = V.frames_test("India")
        tpool = tpool.join(add_ids, on="entity_id", how="semi")
        cols = [c for c in pool.columns if c != "r"]
        pool = pl.concat([pool.select(cols), tpool.select(cols)]).with_row_index("r")
        del tpool
        s1 = PR.attach_keys(s1, "train", ("s1",))
        nx = pl.concat([pl.read_parquet(V.V1 / f"normx_{sp}_{s}.parquet", columns=["entity_id"] + PR.KEYS_X)
                        for sp in ("train", "test") for s in ("s2", "s3")]).rename({c: f"k_{c}" for c in PR.KEYS_X})
        pool = pool.join(nx, on="entity_id", how="left", maintain_order="left")
        del nx
        t0 = time.time()
        c = V.build_context(cand, s1, pool)
        tm["context_s"] = time.time() - t0
        del cand
        gc.collect()
        valq = (s1.select(pl.col("q").cast(pl.Int32), pl.col("entity_id").alias("s1_id"))
                .join(e.select("s1_id"), on="s1_id", how="semi").select("q"))
        c = c.join(valq, on="q", how="semi").sort("q", "r")
        info["val_union_pairs"] = c.height
        kc = prune_context(c, s1, pool, pr_m, thr, tm)
        del c
        xs1, xpool = XF.load_universe_frames("IN")
        _, xtp = XF.load_test_frames("India")
        xpool = pl.concat([xpool, xtp.join(add_ids, on="entity_id", how="semi").select(xpool.columns)])
        del xtp
        xs1, xpool = XF.prepare(xs1, xpool)
        rid = pool["entity_id"].gather(kc["r"])
        recs = pl.concat([V.load_recs("train", rid), V.load_recs("test", rid)])
        out = score_kept(kc, s1, pool, xs1, xpool, recs, m1, m2, tm)
        out = out.join(truth.select("s1_id", "rec_id").with_columns(y=pl.lit(1, pl.Int8)), on=["s1_id", "rec_id"],
                       how="left").with_columns(pl.col("y").fill_null(0).cast(pl.Int8))
        out.write_parquet(spath)
        info.update(val_kept_pairs=out.height, val_kept_per_s1=out.height / e.height,
                    val_union_per_s1=info["val_union_pairs"] / e.height,
                    kept_to_added_records=int(out["rec_id"].is_in(add_ids["entity_id"].implode()).sum()))
        del kc, s1, pool, xs1, xpool, recs
        gc.collect()
        res = {"run": dict(info, **{k: round(v, 1) for k, v in tm.items()})}
        nat = op_scores(op).join(e.select("s1_id"), on="s1_id", how="semi")
        for arm, sc in (("natural", nat), ("augmented", out.select("s1_id", "rec_id", "y", "p"))):
            f_fixed, pe = B0.exact_score(sc, e, truth, *pol["India"])
            bp = B0.best_policies(B0.grid_f(B0.entity_arrays(sc, e)))
            f_opt, _ = B0.exact_score(sc, e, truth, bp["tau1"], bp["tau2"])
            ceil = float(per_entity_f05(sc.filter(pl.col("y") == 1), truth, e.select("s1_id"))["f"].mean())
            res[arm] = dict(f_fixed=f_fixed, f_retuned=f_opt, retuned=(bp["tau1"], bp["tau2"]), ceiling=ceil,
                            cands_per_entity=sc.height / e.height,
                            profile=V.profile(sc.select("s1_id", "p"), B0.apply_policy(sc, *pol["India"]), e.height),
                            breakdown=breakdown(pe).drop("group").to_dicts()[0])
        res["delta_fixed"] = res["augmented"]["f_fixed"] - res["natural"]["f_fixed"]
        v1s = load_json(OUT / "04d_results.json").get("stress", {})
        res["v1_reference"] = {k: v1s.get(k) for k in ("delta_fixed_full",)}
        res["v1_reference"].update(natural=v1s.get("natural_full", {}).get("f_fixed"),
                                   augmented=v1s.get("augmented_full", {}).get("f_fixed"))
        res_set(["ops", op, "stress"], res)
        r.nums.update(**{k: v for k, v in res["run"].items()}, natural=res["natural"]["f_fixed"],
                      augmented=res["augmented"]["f_fixed"], delta=res["delta_fixed"],
                      augmented_retuned=res["augmented"]["f_retuned"], ceiling_nat=res["natural"]["ceiling"],
                      ceiling_aug=res["augmented"]["ceiling"], cands_nat=res["natural"]["cands_per_entity"],
                      cands_aug=res["augmented"]["cands_per_entity"])
        r.outs += [rel(cpath), rel(spath)]


def load_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------------------------------------------------------------
# test
# ---------------------------------------------------------------------------------------------------------------------
def test_countries() -> list[str]:
    return V.test_countries()


def stage_predict_test(op: str, blocking: str = "fresh", countries=None):
    from src.v1 import candidates as C
    pr_m, m1, m2 = _models(op)
    thr = OPS[op]
    d = op_dir(op)
    for ctry in countries or test_countries():
        path = d / f"pred_test_{ctry}.parquet"
        with Run(f"[{op}] test {ctry}: blocking ({blocking}) -> blocking-time context over the full union -> cheap "
                 f"flags -> pruner (thr {thr}, cap {CAP}) -> expensive features, stage 1, stage 2 on kept pairs "
                 f"only") as r:
            tm, info = {}, {}
            t0 = time.time()
            if blocking == "fresh":
                q, p = C.test_frames(ctry)
                cand, st = C.make_candidates(q, p, tag=f"v11_test_{ctry}", max_q=C.MAX_Q.get(ctry, C.MAX_Q_DEFAULT))
                cand = C._finish(cand, q, p).drop("q", "r")
                del q, p
                tm["blocking_s"] = time.time() - t0
                info["blocking_hub_threshold"] = st["hub_threshold"]
                # determinism check against A1's cached candidate file of the same country
                old = pl.read_parquet(V.V1 / f"cand_test_{ctry}.parquet", columns=["s1_id", "rec_id", "methods"])
                same = cand.select("s1_id", "rec_id", "methods").join(old, on=["s1_id", "rec_id"], how="inner",
                                                                      suffix="_old")
                info.update(blocking_pairs_cached=old.height, blocking_pairs_same=same.height,
                            blocking_only_fresh=cand.height - same.height, blocking_only_cached=old.height - same.height,
                            blocking_methods_differ=int((same["methods"] != same["methods_old"]).sum()))
                del old, same
            else:
                cand = pl.read_parquet(V.V1 / f"cand_test_{ctry}.parquet")
                tm["blocking_s"] = 0.0
            gc.collect()
            info["pairs_union"] = cand.height
            t0 = time.time()
            s1, pool = V.frames_test(ctry)
            s1 = PR.attach_keys(s1, "test", ("s1",))
            pool = PR.attach_keys(pool, "test", ("s2", "s3"))
            tm["frames_s"] = time.time() - t0
            t0 = time.time()
            c = V.build_context(cand, s1, pool)
            tm["context_s"] = time.time() - t0
            del cand
            gc.collect()
            info["queries"] = s1.height
            kc = prune_context(c, s1, pool, pr_m, thr, tm)
            info["pairs_kept"] = kc.height
            del c
            gc.collect()
            t0 = time.time()
            xs1, xpool = XF.prepare(*XF.load_test_frames(ctry))
            recs = V.load_recs("test", pool["entity_id"].gather(kc["r"]))
            tm["entity_prep_s"] = time.time() - t0
            out = score_kept(kc, s1, pool, xs1, xpool, recs, m1, m2, tm)
            out.write_parquet(path)
            info.update(pairs_scored=out.height, queries_scored=out["s1_id"].n_unique(),
                        rescored_s2=int(out["p2"].is_not_null().sum()))
            assert info["queries_scored"] == info["queries"], "a test S1 has no kept candidate"
            tm = {k: round(v, 1) for k, v in tm.items()}
            r.nums.update(**info, **tm)
            r.outs.append(rel(path))
            res_set(["test", op, "info", ctry], dict(**info, **tm, total_s=round(time.time() - r.t0, 1),
                                                     peak_rss_gb=round(V.MEM.run_peak, 2)))
            del kc, s1, pool, xs1, xpool, recs, out
            gc.collect()


def stage_write_test(op: str):
    pol = op_policy(op)
    d = op_dir(op)
    with Run(f"[{op}] write output_v11 (matching_results.tsv, candidate_pairs.tsv = exactly the pairs the matcher "
             f"scored) + profiles") as r:
        preds, cands, profs = [], [], {}
        s1_meta = pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "row_idx", "country"])
        for ctry in test_countries():
            pr = pl.read_parquet(d / f"pred_test_{ctry}.parquet")
            t = pol.get(ctry, pol["pooled"])
            pred = B0.apply_policy(pr.select("s1_id", "rec_id", "p"), *t)
            n_ent = s1_meta.filter(pl.col("country") == ctry).height
            profs[ctry] = dict(V.profile(pr.select("s1_id", "p"), pred, n_ent), tau1=t[0], tau2=t[1],
                               cands_per_entity=pr.height / n_ent,
                               cands_max=int(pr.group_by("s1_id").len()["len"].max()))
            profs[ctry].update(V.diag_rates(pred.join(pr, on=["s1_id", "rec_id"], how="left")))
            preds.append(pred)
            cands.append(pr.select("s1_id", "rec_id"))
            r.nums[f"{ctry}_tau"] = str(t)
            r.nums[f"{ctry}_cands_per_s1"] = round(pr.height / n_ent, 3)
            del pr
        pred, cand = pl.concat(preds), pl.concat(cands)
        s1_all = s1_meta.sort("row_idx")
        OUTDIR.mkdir(exist_ok=True)

        def _write(pairs, col, path):
            g = pairs.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(",").alias(col))
            df = (s1_all.select(pl.col("entity_id").alias("source1_entity_id"))
                  .join(g.rename({"s1_id": "source1_entity_id"}), on="source1_entity_id", how="left",
                        maintain_order="left").with_columns(pl.col(col).fill_null("")))
            df.write_csv(path, separator="\t", quote_style="never")
            return df

        mdf = _write(pred, "matched_entity_ids", OUTDIR / "matching_results.tsv")
        cdf = _write(cand, "candidate_entity_ids", OUTDIR / "candidate_pairs.tsv")
        assert pred.join(cand, on=["s1_id", "rec_id"], how="anti").height == 0, "a match outside the candidates"
        assert (cdf["candidate_entity_ids"] == "").sum() == 0, "an S1 without candidates"
        r.nums.update(rows=mdf.height, pred_pairs=pred.height, cand_pairs=cand.height,
                      empty_matches=int((mdf["matched_entity_ids"] == "").sum()),
                      bytes_matching=(OUTDIR / "matching_results.tsv").stat().st_size,
                      bytes_candidates=(OUTDIR / "candidate_pairs.tsv").stat().st_size)
        r.outs += [rel(OUTDIR / "matching_results.tsv"), rel(OUTDIR / "candidate_pairs.tsv")]
        res_set(["test", op, "profiles"], profs)
        res_set(["test", op, "files"], {k: r.nums[k] for k in ("rows", "pred_pairs", "cand_pairs", "empty_matches",
                                                                "bytes_matching", "bytes_candidates")})
    stage_validate(op)


def stage_validate(op: str):
    with Run(f"[{op}] validate_submission.py --check-ids on output_v11") as r:
        from src.datapath import student_resource
        sr = student_resource()
        cmd = [sys.executable, str(sr / "utils" / "validate_submission.py"), "--matching",
               str(OUTDIR / "matching_results.tsv"), "--candidate", str(OUTDIR / "candidate_pairs.tsv"), "--test-dir",
               str(sr / "dataset" / "test"), "--check-ids"]
        pr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        txt = (pr.stdout + "\n" + pr.stderr).strip()
        (OUT / "05b_validate_submission.out").write_text(txt, encoding="utf-8")
        say(txt[-3000:])
        verdict = "PASS" if ("PASS — no blocking issues" in txt and pr.returncode == 0) else "CHECK OUTPUT"
        r.nums.update(returncode=pr.returncode, verdict=verdict)
        r.outs.append("eda_outputs/05b_validate_submission.out")
        res_set(["test", op, "validator"], dict(returncode=pr.returncode, verdict=verdict, tail=txt[-2000:]))


def stage_test_checks(op: str):
    pol = op_policy(op)
    d = op_dir(op)
    with Run(f"[{op}] test checks: +K same-name same-street decoys among test predictions (03_decoy_check.decoys), "
             f"v1.1 vs v1") as r:
        D = V._decoy_module()
        te1 = D.keyed(CACHE / "norm_test_s1.parquet")
        tep = pl.concat([D.keyed(CACHE / "norm_test_s2.parquet"), D.keyed(CACHE / "norm_test_s3.parquet")])
        pol1 = V.final_policy()
        out = {}
        for ctry in test_countries():
            s1c = te1.filter(pl.col("country") == ctry)
            dec = D.decoys(s1c, tep.filter(pl.col("country") == ctry))
            for lv, path, pp in (("v11", d / f"pred_test_{ctry}.parquet", pol),
                                 ("v1", V.WORK / f"pred_test_{ctry}.parquet", pol1)):
                pr = pl.read_parquet(path, columns=["s1_id", "rec_id", "p"])
                pred = B0.apply_policy(pr, *pp.get(ctry, pp["pooled"]))
                z = (dec.join(pred.with_columns(pred=pl.lit(True)), on=["s1_id", "rec_id"], how="left")
                     .join(pr.select("s1_id", "rec_id").with_columns(cand=pl.lit(True)), on=["s1_id", "rec_id"],
                           how="left").with_columns(pl.col("pred", "cand").fill_null(False)))
                hard = z.filter(pl.col("d").is_in(D.K_HARD))
                out[f"{lv}_{ctry}"] = {
                    "plusK_pairs_per_s1": dec.height / s1c.height,
                    "plusK_in_candidates": float(z["cand"].mean()) if z.height else None,
                    "plusK_predicted_rate": float(z["pred"].mean()) if z.height else None,
                    "hard_plusK_predicted_rate": float(hard["pred"].mean()) if hard.height else None,
                    "hard_plusK_predicted_per_1000_s1": 1000 * int(hard["pred"].sum()) / s1c.height}
                r.nums[f"{lv}_{ctry}_hard_per1000"] = round(out[f"{lv}_{ctry}"]["hard_plusK_predicted_per_1000_s1"], 3)
        res_set(["test", op, "decoys"], out)
    with Run(f"[{op}] test checks: label-free agreement v1 -> v1.1 per country (v1 predictions kept in the pruned "
             f"candidates / still predicted; acronym-record predictions separately)") as r:
        agr = {}
        for ctry in test_countries():
            p1 = pl.read_parquet(V.WORK / f"pred_test_{ctry}.parquet", columns=["s1_id", "rec_id", "p", "r_is_acr"])
            p11 = pl.read_parquet(d / f"pred_test_{ctry}.parquet", columns=["s1_id", "rec_id", "p"])
            pr1 = B0.apply_policy(p1, *pol1.get(ctry, pol1["pooled"])).join(
                p1.select("s1_id", "rec_id", "r_is_acr"), on=["s1_id", "rec_id"], how="left")
            pr11 = B0.apply_policy(p11, *pol.get(ctry, pol["pooled"]))
            z = (pr1.join(p11.select("s1_id", "rec_id").with_columns(cand=pl.lit(True)), on=["s1_id", "rec_id"],
                          how="left")
                 .join(pr11.with_columns(pred=pl.lit(True)), on=["s1_id", "rec_id"], how="left")
                 .with_columns(pl.col("cand", "pred").fill_null(False)))
            acr = z.filter(pl.col("r_is_acr") == 1)
            agr[ctry] = {"v1_pred_pairs": pr1.height, "v11_pred_pairs": pr11.height,
                         "v1_preds_in_v11_candidates": float(z["cand"].mean()),
                         "v1_preds_still_predicted": float(z["pred"].mean()),
                         "v11_preds_not_predicted_by_v1": pr11.join(pr1, on=["s1_id", "rec_id"], how="anti").height,
                         "v1_acronym_preds": acr.height,
                         "v1_acronym_preds_in_v11_candidates": float(acr["cand"].mean()) if acr.height else None,
                         "v1_acronym_preds_still_predicted": float(acr["pred"].mean()) if acr.height else None}
            r.nums[f"{ctry}_v1preds_in_cands"] = round(agr[ctry]["v1_preds_in_v11_candidates"], 5)
            r.nums[f"{ctry}_v1preds_still_pred"] = round(agr[ctry]["v1_preds_still_predicted"], 5)
        res_set(["test", op, "agreement_v1"], agr)


# ---------------------------------------------------------------------------------------------------------------------
VAL_STAGES = {"prune_ablation": stage_prune_ablation, "prune": stage_prune, "rows": stage_rows,
              "train_s1": stage_train_s1, "s2": stage_s2, "evaluate": stage_evaluate, "checks": stage_checks,
              "consistency": stage_consistency, "stress": stage_stress}
OP_STAGES = {"train_s1", "s2", "evaluate", "checks", "consistency", "stress"}
TEST_STAGES = {"predict_test": stage_predict_test, "write_test": stage_write_test, "validate": stage_validate,
               "test_checks": stage_test_checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], required=True)
    ap.add_argument("--stages", default=None)
    ap.add_argument("--op", default="t03", help="operating point(s), comma list of " + ",".join(OPS))  # t03 = adopted
    ap.add_argument("--blocking", choices=["fresh", "cached"], default="fresh", help="test: re-run A1 blocking or read "
                    "data_cache/v1/cand_test_*.parquet")
    ap.add_argument("--countries", default=None)
    ap.add_argument("--universes", default="US_A", help="consistency stage: comma list")
    a = ap.parse_args()
    V.MEM.start()
    ops = a.op.split(",")
    if a.mode == "val":
        for st in (a.stages or "prune_ablation,prune,rows,train_s1,s2,evaluate,checks,consistency").split(","):
            if st in OP_STAGES:
                for op in ops:
                    if st == "consistency":
                        stage_consistency(op, tuple(a.universes.split(",")))
                    else:
                        VAL_STAGES[st](op)
            else:
                VAL_STAGES[st]()
    else:
        assert len(ops) == 1
        for st in (a.stages or "predict_test,write_test,test_checks").split(","):
            if st == "predict_test":
                stage_predict_test(ops[0], a.blocking, a.countries.split(",") if a.countries else None)
            else:
                TEST_STAGES[st](ops[0])
    say(f"process peak RSS {V.MEM.peak:.1f} GB")


if __name__ == "__main__":
    main()
