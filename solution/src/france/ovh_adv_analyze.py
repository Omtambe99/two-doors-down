"""A-adv step 2-3: adversarial validation on v1.1 pair-feature vectors + per-feature PSI / KS.

Samples (built by ovh_adv_build.py, data_cache/fr/ovh/adv/): kept pairs (t03) of 50K S1 each from
TEST France / US / India (recomputed through the v1.1 path, exact), VAL US / India (fold 0) and TRAIN US / India
(folds 1-4 = the matcher's training rows; stage-1 p is OOF there); plus pre-pruning union rows of ~20K S1 each.

Subsets of kept pairs: all; top1 (highest final p of the query); pos (predicted by v1.1's two-tau policy of the
country, France pooled 0.49/0.74; before one-owner); amb (0.05 <= final p <= 0.95).
Feature sets: s1 = the 72 stage-1 features; s2 = the 47 stage-2-only features (rows rescored by stage 2);
pr = the 34 pruner features on the union rows (subsets all / top1 by pp / kept / border pp in [0.01, 0.10]).

Adversarial classifier: LightGBM (150 trees, 31 leaves, lr 0.1), classes balanced by sub-sampling (<= 60K rows per
class), 3-fold CV grouped by S1 -> OOF AUC; gain shares averaged over the folds.
PSI: 10 quantile bins of the two samples pooled (a bin per value when <= 12 distinct values; a value equal to a bin
edge gets its own bin so point masses are not merged; NaN its own bin), eps 1e-4.  KS: two-sample statistic on non-NaN
values.  r_indeg_rel is dequantized for all of this (see dequantize: its value lattice identifies the universe).
  python -m src.france.ovh_adv_analyze adv      # adversarial AUC table + gains
  python -m src.france.ovh_adv_analyze psi      # PSI / KS table + flags
  python -m src.france.ovh_adv_analyze greedy   # greedy drop-the-top-feature AUC curves
"""
from __future__ import annotations

from src.france import ovh_adv_common as C  # noqa: I001

import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import src.baseline_v0 as B0  # noqa: E402
import src.baseline_v1 as V  # noqa: E402
import src.baseline_v11 as H  # noqa: E402
from src.france.ovh_adv_build import S2F  # noqa: E402

S1F = list(V.L2_FEATS)
PRF = list(H.PRUNER_FEATS)
FSETS = {"s1": S1F, "s2": S2F, "pr": PRF}
MAX_PER_CLASS = 60_000
SETS = ["test_France", "test_US", "test_India", "val_US", "val_India", "train_US", "train_India"]


def country_of(s: str) -> str:
    return s.split("_")[1]


def dequantize(df: pl.DataFrame, name: str, seed: int = 0) -> pl.DataFrame:
    """r_indeg_rel = k / m with k the record's integer in-degree and m the universe's mean in-degree, so its VALUE
    LATTICE identifies the universe (test France m = 9.877, US 9.055, India 9.796; val US_A 9.255, US_B 9.259,
    IN 12.366): an adversarial tree separates universes on it with no distribution shift at all (US test vs US val
    AUC 0.9997, 95% of the gain on r_indeg_rel).  For adversarial / PSI / density use only, replace it by
    (k + U(-0.5, 0.5)) / m, which keeps the relative scale the matcher sees and removes the lattice."""
    if "r_indeg_rel" not in df.columns:
        return df
    if name.startswith("test"):
        u = pl.lit(name)
    else:
        from src.split import load_split
        df = df.join(load_split().select("s1_id", "universe"), on="s1_id", how="left", maintain_order="left")
        u = pl.col("universe")
    df = df.with_columns(_u=u)
    m = df.group_by("_u").agg(_m=1.0 / pl.col("r_indeg_rel").cast(pl.Float64).min())
    df = df.join(m, on="_u", how="left", maintain_order="left")
    rng = np.random.default_rng(seed)
    k = (pl.col("r_indeg_rel").cast(pl.Float64) * pl.col("_m")).round(0)
    df = df.with_columns(r_indeg_rel=((k + pl.Series(rng.uniform(-0.5, 0.5, df.height))) / pl.col("_m")).cast(pl.Float32))
    return df.drop([c for c in ("_u", "_m", "universe") if c in df.columns])


def load_kept(name: str, deq: bool = True) -> pl.DataFrame:
    df = pl.read_parquet(C.WORK / f"kept_{name}.parquet")
    if deq:
        df = dequantize(df, name)
    ctry = country_of(name)
    x = df.select("s1_id", "rec_id", "p").sort(["s1_id", "p"], descending=[False, True]).with_columns(
        rk_p=pl.int_range(pl.len()).over("s1_id"))
    pred = B0.apply_policy(df.select("s1_id", "rec_id", "p"), *C.TAU[ctry]).with_columns(pos=pl.lit(True))
    df = (df.join(x.select("s1_id", "rec_id", "rk_p"), on=["s1_id", "rec_id"], how="left")
          .join(pred, on=["s1_id", "rec_id"], how="left")
          .with_columns(pl.col("pos").fill_null(False), top1=pl.col("rk_p") == 0,
                        amb=(pl.col("p") >= 0.05) & (pl.col("p") <= 0.95), has_s2=pl.col(S2F[0]).is_not_null(),
                        set=pl.lit(name)))
    return df


def load_union(name: str, deq: bool = True) -> pl.DataFrame:
    df = pl.read_parquet(C.WORK / f"union_{name}.parquet")
    if deq:
        df = dequantize(df, name)
    return df.with_columns(top1=pl.col("rk_pp") == 1, border=(pl.col("pp") >= 0.01) & (pl.col("pp") <= 0.10),
                           set=pl.lit(name))


def subset(df: pl.DataFrame, sub: str, kind: str) -> pl.DataFrame:
    if kind == "kept":
        f = {"all": pl.lit(True), "top1": pl.col("top1"), "pos": pl.col("pos"), "amb": pl.col("amb")}[sub]
    else:
        f = {"all": pl.lit(True), "top1": pl.col("top1"), "kept": pl.col("kept"), "border": pl.col("border")}[sub]
    return df.filter(f)


def xmat(df: pl.DataFrame, feats: list[str]) -> np.ndarray:
    return V.to_matrix(df, feats)


# ---------------------------------------------------------------------------------------------------------------------
# adversarial classifier
# ---------------------------------------------------------------------------------------------------------------------
ADV_PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=int(C.THREADS))


def balanced(a: pl.DataFrame, b: pl.DataFrame, seed: int = 0, cap: int = MAX_PER_CLASS):
    """Sub-sample whole S1 groups so that each class has <= cap rows and both classes have the same row count."""
    n = min(a.height, b.height, cap)
    out = []
    for df in (a, b):
        if df.height > n:
            ids = df.select("s1_id").unique().sort("s1_id").sample(fraction=1.0, shuffle=True, seed=seed)
            cnt = df.group_by("s1_id").len().join(ids.with_row_index("o"), on="s1_id").sort("o")
            keep = cnt.filter(pl.col("len").cum_sum() <= n).select("s1_id")
            df = df.join(keep, on="s1_id", how="semi")
        out.append(df)
    return out


def adv_cv(a: pl.DataFrame, b: pl.DataFrame, feats: list[str], rounds: int = 150, folds: int = 3, seed: int = 0,
           return_oof: bool = False):
    """a = positive class (e.g. France), b = negative.  3-fold CV grouped by S1 -> OOF AUC, mean gain shares."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    a, b = balanced(a, b, seed)
    X = np.vstack([xmat(a, feats), xmat(b, feats)])
    y = np.r_[np.ones(a.height), np.zeros(b.height)].astype(np.float32)
    g = pl.concat([a.select("s1_id"), b.select("s1_id")])["s1_id"]
    fid = (g.hash(seed=11) % folds).to_numpy().astype(np.int64)
    oof = np.zeros(len(y), np.float64)
    gain = np.zeros(len(feats))
    for k in range(folds):
        tr, te = fid != k, fid == k
        m = lgb.train(ADV_PARAMS, lgb.Dataset(X[tr], y[tr], feature_name=list(feats), free_raw_data=True), rounds)
        oof[te] = m.predict(X[te], num_threads=int(C.THREADS))
        gi = m.feature_importance("gain")
        gain += gi / max(gi.sum(), 1e-12)
    auc = float(roc_auc_score(y, oof))
    gains = sorted(zip(feats, gain / folds), key=lambda t: -t[1])
    if return_oof:
        return auc, gains, a, b, oof
    return auc, gains, a.height, b.height


TASKS = [  # (name, positive sets, negative sets)
    ("FR_vs_USIN_test", ["test_France"], ["test_US", "test_India"]),
    ("FR_vs_US_test", ["test_France"], ["test_US"]),
    ("FR_vs_IN_test", ["test_France"], ["test_India"]),
    ("US_vs_IN_test", ["test_US"], ["test_India"]),
    ("FR_test_vs_USIN_val", ["test_France"], ["val_US", "val_India"]),
    ("US_test_vs_US_val", ["test_US"], ["val_US"]),
    ("IN_test_vs_IN_val", ["test_India"], ["val_India"]),
    ("US_val_vs_IN_val", ["val_US"], ["val_India"]),
]
CORE_TASKS = {"FR_vs_USIN_test", "FR_vs_US_test", "FR_vs_IN_test", "US_vs_IN_test", "FR_test_vs_USIN_val"}


def _mix(frames: dict, names: list[str]) -> pl.DataFrame:
    """equal share of each named set (so that US+India is a 50/50 mix, as the matcher's training rows)."""
    if len(names) == 1:
        return frames[names[0]]
    n = min(frames[x].height for x in names)
    return pl.concat([frames[x].head(n) if frames[x].height == n else frames[x].join(
        frames[x].select("s1_id").unique().sort("s1_id").sample(fraction=1.0, shuffle=True, seed=1).head(
            int(frames[x]["s1_id"].n_unique() * n / frames[x].height)), on="s1_id", how="semi") for x in names],
        how="diagonal_relaxed")


def stage_adv():
    rows, gains_rows = [], []
    with C.Run("adversarial CV AUC: 8 tasks x subsets (kept: all/top1/pos/amb; union: all/top1/kept/border) x "
               "feature sets (s1 72 / s2 47 / pruner 34); balanced <= 60K rows per class, 3-fold grouped by S1") as r:
        kept = {s: load_kept(s) for s in SETS if (C.WORK / f"kept_{s}.parquet").exists()}
        union = {s: load_union(s) for s in SETS if (C.WORK / f"union_{s}.parquet").exists()}
        for tname, pos, neg in TASKS:
            if not all(s in kept for s in pos + neg):
                continue
            core = tname in CORE_TASKS
            plan = []
            for sub in (("all", "top1", "pos", "amb") if core else ("all",)):
                plan.append(("s1", "kept", sub))
                plan.append(("s2", "kept", sub))
            for sub in (("all", "top1", "kept", "border") if core else ("all",)):
                plan.append(("pr", "union", sub))
            for fs, kind, sub in plan:
                src = kept if kind == "kept" else union
                if not all(s in src for s in pos + neg):
                    continue
                t0 = time.time()
                a = _mix({s: subset(src[s], sub, kind) for s in pos}, pos)
                b = _mix({s: subset(src[s], sub, kind) for s in neg}, neg)
                if fs == "s2":
                    a, b = a.filter(pl.col("has_s2")), b.filter(pl.col("has_s2"))
                auc, gains, na, nb = adv_cv(a, b, FSETS[fs])
                top = ", ".join(f"{f} {g:.2f}" for f, g in gains[:6])
                rows.append(dict(task=tname, fset=fs, subset=sub, auc=auc, n_pos=na, n_neg=nb, top_features=top,
                                 sec=round(time.time() - t0, 1)))
                for rank, (f, g) in enumerate(gains[:15]):
                    gains_rows.append(dict(task=tname, fset=fs, subset=sub, rank=rank + 1, feature=f, gain_share=g))
                C.say(f"{tname} {fs} {sub}: AUC {auc:.4f} ({na}/{nb}) {top}")
                r.nums[f"{tname}|{fs}|{sub}"] = round(auc, 4)
        pl.DataFrame(rows).write_csv(C.TAB / "adv_auc.csv")
        pl.DataFrame(gains_rows).write_csv(C.TAB / "adv_gains.csv")
        r.outs += [C.rel(C.TAB / "adv_auc.csv"), C.rel(C.TAB / "adv_gains.csv")]
        C.res_set(["adv_auc"], rows)


# ---------------------------------------------------------------------------------------------------------------------
# PSI / KS
# ---------------------------------------------------------------------------------------------------------------------
def psi_ks(a: np.ndarray, b: np.ndarray, nb: int = 10, eps: float = 1e-4) -> dict:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    na_a, na_b = np.isnan(a), np.isnan(b)
    av, bv = a[~na_a], b[~na_b]
    both = np.concatenate([av, bv])
    out = dict(null_a=float(na_a.mean()) if len(a) else np.nan, null_b=float(na_b.mean()) if len(b) else np.nan)
    if len(both) == 0:
        return dict(out, psi=0.0, ks=0.0, med_a=np.nan, med_b=np.nan, mean_a=np.nan, mean_b=np.nan)
    uq = np.unique(both)
    if len(uq) <= 12:
        ia, ib = np.searchsorted(uq, av), np.searchsorted(uq, bv)
        k = len(uq)
    else:
        # quantile edges; a value equal to an edge gets its own bin (point masses, e.g. rank_r = 1, are not merged
        # with the open interval next to them)
        edges = np.unique(np.quantile(both, np.linspace(0, 1, nb + 1)[1:-1]))

        def _bin(v):
            i = np.searchsorted(edges, v, side="left")
            eq = (i < len(edges)) & (edges[np.minimum(i, len(edges) - 1)] == v)
            return 2 * i + eq.astype(np.int64)
        ia, ib = _bin(av), _bin(bv)
        k = 2 * len(edges) + 2
    ca = np.bincount(ia, minlength=k).astype(np.float64)
    cb = np.bincount(ib, minlength=k).astype(np.float64)
    ca = np.r_[ca, na_a.sum()]
    cb = np.r_[cb, na_b.sum()]
    pa = np.clip(ca / max(ca.sum(), 1), eps, None)
    pb = np.clip(cb / max(cb.sum(), 1), eps, None)
    psi = float(np.sum((pa - pb) * np.log(pa / pb)))
    if len(av) and len(bv):
        s_a, s_b = np.sort(av), np.sort(bv)
        ks = float(np.max(np.abs(np.searchsorted(s_a, uq, side="right") / len(s_a)
                                 - np.searchsorted(s_b, uq, side="right") / len(s_b))))
    else:
        ks = np.nan
    return dict(out, psi=psi, ks=ks, med_a=float(np.median(av)) if len(av) else np.nan,
                med_b=float(np.median(bv)) if len(bv) else np.nan, mean_a=float(av.mean()) if len(av) else np.nan,
                mean_b=float(bv.mean()) if len(bv) else np.nan)


PAIRS = [("FR_US", "test_France", "test_US"), ("FR_IN", "test_France", "test_India"),
         ("US_IN", "test_US", "test_India"), ("FR_TR", "test_France", "train_USIN"),
         ("US_TR", "test_US", "train_USIN"), ("IN_TR", "test_India", "train_USIN"),
         ("USval_IN_val", "val_US", "val_India")]


def stage_psi():
    with C.Run("per-feature PSI / KS: FR-US, FR-IN, US-IN (test), FR/US/IN test vs TRAIN US+IN (matcher's training "
               "rows), on kept subsets all/top1/pos/amb (s1 + s2 features) and union subsets (pruner features); "
               "flags") as r:
        kept = {s: load_kept(s) for s in SETS}
        union = {s: load_union(s) for s in SETS}
        for src in (kept, union):
            src["train_USIN"] = pl.concat([src["train_US"], src["train_India"]], how="diagonal_relaxed")
        rows = []
        for kind, src, feats_by in (("kept", kept, [("s1", S1F), ("s2", S2F)]), ("union", union, [("pr", PRF)])):
            subs = ("all", "top1", "pos", "amb") if kind == "kept" else ("all", "top1", "kept", "border")
            for sub in subs:
                for fs, feats in feats_by:
                    frames = {}
                    for s, df in src.items():
                        # train kept rows: subsets use the OOF stage-1 p (no OOF stage-2 p exists for them)
                        d = subset(df, sub, kind)
                        if fs == "s2":
                            d = d.filter(pl.col("has_s2")) if "has_s2" in d.columns else d
                        frames[s] = d
                    for f in feats:
                        rec = dict(kind=kind, subset=sub, fset=fs, feature=f)
                        for pname, sa, sb in PAIRS:
                            st = psi_ks(frames[sa][f].cast(pl.Float64).fill_null(np.nan).to_numpy(),
                                        frames[sb][f].cast(pl.Float64).fill_null(np.nan).to_numpy())
                            rec[f"psi_{pname}"] = st["psi"]
                            rec[f"ks_{pname}"] = st["ks"]
                            if pname in ("FR_US", "FR_IN", "US_IN"):
                                rec[f"med_{sa.split('_')[1]}"] = st["med_a"]
                                rec[f"mean_{sa.split('_')[1]}"] = st["mean_a"]
                                rec[f"null_{sa.split('_')[1]}"] = st["null_a"]
                            if pname == "US_IN":
                                rec["med_India"], rec["mean_India"], rec["null_India"] = st["med_b"], st["mean_b"], \
                                    st["null_b"]
                            if pname == "FR_TR":
                                rec["med_train"], rec["mean_train"], rec["null_train"] = st["med_b"], st["mean_b"], \
                                    st["null_b"]
                        rows.append(rec)
        t = pl.DataFrame(rows).with_columns(
            fr_shift_psi=pl.min_horizontal("psi_FR_US", "psi_FR_IN"),
            fr_shift_ks=pl.min_horizontal("ks_FR_US", "ks_FR_IN"))
        t = t.with_columns(
            flag=((pl.col("fr_shift_psi") >= 0.2) & (pl.col("fr_shift_psi") >= 2 * pl.col("psi_US_IN")))
            | ((pl.col("psi_FR_TR") >= 0.25) & (pl.col("psi_FR_TR") >= 3 * pl.max_horizontal("psi_US_TR",
                                                                                              "psi_IN_TR"))),
            ratio_vs_USIN=pl.col("fr_shift_psi") / pl.max_horizontal(pl.col("psi_US_IN"), pl.lit(0.01)))
        t.write_csv(C.TAB / "psi_ks.csv")
        r.outs.append(C.rel(C.TAB / "psi_ks.csv"))
        fl = t.filter(pl.col("flag"))
        r.nums.update(rows=t.height, flagged_rows=fl.height,
                      flagged_features=",".join(sorted(fl["feature"].unique().to_list())))
        C.res_set(["psi_flagged"], sorted(fl["feature"].unique().to_list()))


# ---------------------------------------------------------------------------------------------------------------------
# greedy drop-the-top-feature curves (how concentrated is the shift?)
# ---------------------------------------------------------------------------------------------------------------------
def stage_greedy(steps: int = 20):
    with C.Run(f"greedy adversarial curves: drop the top-gain feature {steps} times (s1 72 features, all kept "
               f"pairs): FR vs US+IN test, FR test vs TRAIN US+IN, US vs IN test (reference)") as r:
        kept = {s: load_kept(s) for s in SETS}
        rows = []
        for tname, pos, neg in (("FR_vs_USIN_test", ["test_France"], ["test_US", "test_India"]),
                                ("FR_test_vs_TRAIN_USIN", ["test_France"], ["train_US", "train_India"]),
                                ("US_vs_IN_test", ["test_US"], ["test_India"])):
            a = _mix(kept, pos)
            b = _mix(kept, neg)
            feats = list(S1F)
            for step in range(steps + 1):
                auc, gains, _, _ = adv_cv(a, b, feats, rounds=100)
                rows.append(dict(task=tname, step=step, n_feats=len(feats), auc=auc, top=gains[0][0],
                                 top_gain=gains[0][1], next3=", ".join(f for f, _ in gains[1:4])))
                C.say(f"greedy {tname} step {step}: AUC {auc:.4f} top {gains[0][0]} {gains[0][1]:.2f}")
                feats.remove(gains[0][0])
            r.nums[f"{tname}_auc0"] = rows[-steps - 1]["auc"]
            r.nums[f"{tname}_auc{steps}"] = rows[-1]["auc"]
        pl.DataFrame(rows).write_csv(C.TAB / "adv_greedy.csv")
        r.outs.append(C.rel(C.TAB / "adv_greedy.csv"))
        C.res_set(["adv_greedy"], rows)


if __name__ == "__main__":
    C.MEM.start()
    for st in sys.argv[1].split(","):
        {"adv": stage_adv, "psi": stage_psi, "greedy": stage_greedy}[st]()
