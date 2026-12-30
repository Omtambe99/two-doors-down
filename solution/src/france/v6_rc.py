"""France v6, step 2: v6's stage-1 p for every claimant pool, the density check and the rc features
(src/v1/rc_features.py definitions) of every row set.  = v5_rc with v6's stage 1 and one more universe, FR_test.

  python -m src.france.v6_rc p1          # v6 full-model stage-1 p: real val fold 0 (t03 kept rows), FR_v2 fold 0,
                                         # FR_b1 all folds, test France (all kept pairs; + the OOF-like p of fold
                                         # model k on the S1 of France fold k, full model on fold 0)
  python -m src.france.v6_rc density     # other claimants per stage-2 row: test France vs every pool
  python -m src.france.v6_rc feats [--real-thin 0.3] [--fr-thin 0] [--seeds 0,1,2] [--eval-fracs 0,0.3,0.5]
Pools (label-free; stage-1 p only):
  real US_A / US_B / IN training rows   v6 OOF p of the training queries thinned R (hash seed of the stage-2 seed)
                                        + v6 full-model p of the val fold-0 queries
  FR_v2 training rows                   v6 OOF p of folds 1-4 thinned F + full-model p of fold 0
  FR_test training rows (pseudo)        the OOF-like p of EVERY test France kept pair (fold model k on fold k,
                                        full model on fold 0; no thinning: the pool IS test France)
  FR_v2 / FR_b1 / real val rows         training-role claimants thinned at the eval fraction (hash seed 3) + fold 0
  test France (deployment)              v6 full-model p1 of ALL test France S1 (as v5)
"""
from __future__ import annotations

from src.france import v6_common as C  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.france import ovh_b_test as BTst  # noqa: E402
from src.v1 import rc_features as RCF  # noqa: E402

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

C.repoint()
K = C.K
RC_FEATS = RCF.RC_FEATS
V6 = C.V6
P_FLOOR = C.P_FLOOR
THIN_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def p1_path(what: str):
    return V6 / f"p1_{what}.parquet"


def test_rows_full() -> pl.DataFrame:
    """Test France kept rows with every stage-1 input (test_France_rows + sub1_sim + cexl / cexl_gap_q)."""
    rows = VF.attach(pl.read_parquet(BTst.ROWS), "test")
    return C.C4.attach_cx(rows, C.C4.cx_table("test_France"))


# ---------------------------------------------------------------------------------------------------------------------
def stage_p1():
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    m1, L2 = C.load_s1()
    if not p1_path("realval").exists():
        with C.Run("[v6] p1 real val fold 0: v6 full-model stage-1 p on the t03 kept val rows (sub1_sim + cexl = mean "
                   "of A and B)") as r:
            keys = VF.name_keys("train")
            va = V11.load_op_rows("t03", "val", V.L2_FEATS)
            va = C.C4.attach_cx(VF.attach(va, "train", keys), C.C4.cx_table("real"))
            p = V.predict_np(m1, V.to_matrix(va, L2))
            out = va.select(*K, "y", "universe", "country", "sub", "t").with_columns(p=pl.Series(p, dtype=pl.Float64))
            C.write_atomic(out, p1_path("realval"))
            from sklearn.metrics import roc_auc_score
            r.nums.update(rows=out.height, s1=out["s1_id"].n_unique(), s2_rows=int((out["p"] >= P_FLOOR).sum()),
                          auc=float(roc_auc_score(out["y"].to_numpy(), out["p"].to_numpy())))
            r.outs.append(C.rel(p1_path("realval")))
            del va, keys, out
            gc.collect()
    for tag, flt, what in (("FR_v2", pl.col("fold") == 0, "FR_v2_val"), ("FR_b1", pl.lit(True), "FR_b1_all")):
        if p1_path(what).exists():
            continue
        with C.Run(f"[v6] p1 {what}: v6 full-model stage-1 p on the synthetic {tag} kept rows "
                   f"({'fold 0' if tag == 'FR_v2' else 'all folds'}; sub1_sim + cexl of cexl_syn_{tag})") as r:
            cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
            x = pl.scan_parquet(C.syn_dir(tag) / "rows.parquet").filter(flt).select(K + ["y", "fold"] + cols).collect()
            x = C.C4.attach_cx(VF.attach(x, tag), C.C4.cx_table(tag))
            p = V.predict_np(m1, V.to_matrix(x, L2))
            out = x.select(*K, "y", "fold").with_columns(universe=pl.lit(tag), p=pl.Series(p, dtype=pl.Float64))
            C.write_atomic(out, p1_path(what))
            from sklearn.metrics import roc_auc_score
            v0 = out.filter(pl.col("fold") == 0)
            r.nums.update(rows=out.height, s1=out["s1_id"].n_unique(), s2_rows=int((out["p"] >= P_FLOOR).sum()),
                          auc_fold0=float(roc_auc_score(v0["y"].to_numpy(), v0["p"].to_numpy())))
            r.outs.append(C.rel(p1_path(what)))
            del x, out
            gc.collect()
    if not p1_path("test_France").exists():
        with C.Run("[v6] p1 test France: v6 full-model stage-1 p (p_full) on every kept pair + the OOF-like p (p_oof: "
                   "fold model k on the S1 of France fold k, full model on fold 0); p_oof must equal oof.parquet's p on "
                   "the pseudo training rows") as r:
            x = test_rows_full()
            X = V.to_matrix(x, L2)
            pf = V.predict_np(m1, X)
            fo = x.select("s1_id").join(C.fr_folds(), on="s1_id", how="left")["fold"].to_numpy()
            assert not np.isnan(fo.astype(np.float64)).any()
            po = np.full(X.shape[0], np.nan, np.float64)
            po[fo == 0] = pf[fo == 0]
            for k in (1, 2, 3, 4):
                mk = C.load_s1_fold(k)
                te = fo == k
                po[te] = V.predict_np(mk, X[te])
                del mk
            assert not np.isnan(po).any()
            out = x.select(*K).with_columns(fold=pl.Series(fo).cast(pl.Int16), p_full=pl.Series(pf, dtype=pl.Float64),
                                            p_oof=pl.Series(po, dtype=pl.Float64))
            oof = pl.read_parquet(C.S1D / "oof.parquet", columns=[*K, "universe", "p"]).filter(
                pl.col("universe") == C.FR_TEST)
            j = oof.join(out, on=K, how="left")
            r.nums["pseudo_rows_in_test"] = int(j["p_oof"].is_not_null().sum())
            r.nums["pseudo_p_oof_maxabs_vs_oof"] = float((j["p"].cast(pl.Float64) - j["p_oof"]).abs().max())
            assert r.nums["pseudo_rows_in_test"] == oof.height and r.nums["pseudo_p_oof_maxabs_vs_oof"] < 1e-5, r.nums
            C.write_atomic(out, p1_path("test_France"))
            r.nums.update(pairs=out.height, s1=out["s1_id"].n_unique(), s2_rows_full=int((out["p_full"] >= P_FLOOR).sum()),
                          s2_rows_oof=int((out["p_oof"] >= P_FLOOR).sum()),
                          mean_abs_dp_full_vs_oof=float((out["p_full"] - out["p_oof"]).abs().mean()))
            r.outs.append(C.rel(p1_path("test_France")))
            del x, X, out
            gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
# pools
# ---------------------------------------------------------------------------------------------------------------------
def _thin(df: pl.DataFrame, frac: float, seed: int) -> pl.DataFrame:
    if frac <= 0:
        return df
    return df.join(RCF.thin_keep(df.select("s1_id"), frac, seed), on="s1_id", how="semi")


def oof_pool(universe: str) -> pl.DataFrame:
    return pl.read_parquet(C.S1D / "oof.parquet", columns=[*K, "universe", "p"]).filter(
        pl.col("universe") == universe).select("universe", *K, pl.col("p").cast(pl.Float64))


def pool_real(U: str, frac: float, seed: int) -> pl.DataFrame:
    tr = _thin(oof_pool(U), frac, seed)
    va = pl.read_parquet(p1_path("realval"), columns=[*K, "universe", "p"]).filter(pl.col("universe") == U)
    return pl.concat([tr, va.select("universe", *K, pl.col("p").cast(pl.Float64))])


def pool_fr_v2(frac: float, seed: int) -> pl.DataFrame:
    tr = _thin(oof_pool("FR_v2"), frac, seed)
    va = pl.read_parquet(p1_path("FR_v2_val"), columns=[*K, "universe", "p"])
    return pl.concat([tr, va.select("universe", *K, "p")])


def pool_fr_b1(frac: float, seed: int) -> pl.DataFrame:
    a = pl.read_parquet(p1_path("FR_b1_all"), columns=[*K, "universe", "fold", "p"])
    tr = _thin(a.filter(pl.col("fold") >= 1), frac, seed)
    return pl.concat([tr.select("universe", *K, "p"), a.filter(pl.col("fold") == 0).select("universe", *K, "p")])


def pool_fr_test_train() -> pl.DataFrame:
    """Training pool of the pseudo rows: the OOF-like stage-1 p of EVERY test France kept pair (never thinned)."""
    return pl.read_parquet(p1_path("test_France"), columns=[*K, "p_oof"]).select(
        universe=pl.lit(C.FR_TEST), s1_id="s1_id", rec_id="rec_id", p=pl.col("p_oof"))


def test_pool() -> pl.DataFrame:
    """Deployment pool: v6 full-model p1 of ALL test France S1."""
    return pl.read_parquet(p1_path("test_France"), columns=[*K, "p_full"]).select(
        universe=pl.lit(C.FR_TEST), s1_id="s1_id", rec_id="rec_id", p=pl.col("p_full"))


def val_rows(tag: str) -> pl.DataFrame:
    what = "FR_v2_val" if tag == "FR_v2" else "FR_b1_all"
    return pl.read_parquet(p1_path(what), columns=[*K, "universe", "fold", "p"]).filter(
        (pl.col("fold") == 0) & (pl.col("p") >= P_FLOOR)).select("universe", *K, "p")


def density_row(f: pl.DataFrame) -> dict:
    return dict(rows=f.height, n_oth=float(f["rc_n_oth"].cast(pl.Float64).mean()),
                sh_noth0=float((f["rc_n_oth"] == 0).mean()), sh_mo05=float((f["rc_max_oth"] >= 0.5).mean()),
                n05_oth=float(f["rc_n05_oth"].cast(pl.Float64).mean()),
                n001_oth=float(f["rc_n001_oth"].cast(pl.Float64).mean()))


def stage_density():
    with C.Run("[v6] density: other claimants per stage-2 row (v6 stage-1 p) of test France (full pool / OOF-like pool) "
               f"vs synthetic FR_v2 / FR_b1 val rows, FR_v2 / FR_test / real training rows at thinning {THIN_GRID}") as r:
        out: dict = {}
        tp = test_pool()
        out["test_France"] = density_row(RCF.rc_features(tp.filter(pl.col("p") >= P_FLOOR), tp))
        op = pool_fr_test_train()
        out["test_France_oofpool"] = density_row(RCF.rc_features(op.filter(pl.col("p") >= P_FLOOR), op))
        keys = pl.read_parquet(C.S1D / "s2_keys.parquet", columns=[*K, "universe", "p"])
        out["FR_test_train"] = density_row(RCF.rc_features(keys.filter(pl.col("universe") == C.FR_TEST), op))
        C.say("test France", out["test_France"], "FR_test train rows", out["FR_test_train"])
        for frac in THIN_GRID:
            t = C.ftag(frac)
            out[f"FR_v2_val_{t}"] = density_row(RCF.rc_features(val_rows("FR_v2"), pool_fr_v2(frac, C.EVAL_SEED)))
            out[f"FR_b1_val_{t}"] = density_row(RCF.rc_features(val_rows("FR_b1"), pool_fr_b1(frac, C.EVAL_SEED)))
            out[f"FR_v2_train_{t}"] = density_row(RCF.rc_features(keys.filter(pl.col("universe") == "FR_v2"),
                                                                  pool_fr_v2(frac, C.TRAIN_SEEDS[0])))
            C.say(t, {k: round(v["n_oth"], 4) for k, v in out.items() if k.endswith(t)})
        for U in C.REAL_U:
            for frac in (0.0, C.REAL_THIN):
                out[f"real_{U}_train_{C.ftag(frac)}"] = density_row(RCF.rc_features(
                    keys.filter(pl.col("universe") == U), pool_real(U, frac, C.TRAIN_SEEDS[0])))
        tgt = out["test_France"]["n_oth"]

        def match(prefix):
            xs = np.array(THIN_GRID)
            ys = np.array([out[f"{prefix}_{C.ftag(f)}"]["n_oth"] for f in THIN_GRID])
            if tgt >= ys[0]:
                return 0.0
            if tgt <= ys[-1]:
                return float(xs[-1])
            return float(np.interp(tgt, ys[::-1], xs[::-1]))
        out["match"] = {"target_n_oth": tgt, "FR_v2_train": match("FR_v2_train"), "FR_v2_val": match("FR_v2_val"),
                        "FR_b1_val": match("FR_b1_val")}
        C.res_set(["density"], out)
        for k, v in out.items():
            if k != "match":
                r.nums[f"{k}_n_oth"] = v["n_oth"]
        r.nums.update({f"match_{k}": v for k, v in out["match"].items()})
        print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
def train_rc_path(seed: int, real_thin: float, fr_thin: float):
    return V6 / f"rc_train_s{seed}_r{C.ftag(real_thin)}_f{C.ftag(fr_thin)}.parquet"


def stage_feats(real_thin: float, fr_thin: float, seeds: list[int], eval_fracs: list[float], force: bool = False):
    keys = pl.read_parquet(C.S1D / "s2_keys.parquet", columns=[*K, "universe", "p"])
    for seed in seeds:
        path = train_rc_path(seed, real_thin, fr_thin)
        if path.exists() and not force:
            C.say(f"{path.name}: done already")
            continue
        hs = C.TRAIN_SEEDS[seed]
        with C.Run(f"[v6] rc features [training rows, seed {seed}]: real pool = v6 OOF p thinned {real_thin:.0%} + val "
                   f"fold-0 full-model p (hash seed {hs}); FR_v2 pool = OOF p folds 1-4 thinned {fr_thin:.0%} + fold-0 "
                   f"full-model p; FR_test pool = OOF-like p of every test France pair (no thinning)") as r:
            parts = []
            for U in C.TRAIN_U:
                rows = keys.filter(pl.col("universe") == U)
                if U in C.REAL_U:
                    pool = pool_real(U, real_thin, hs)
                elif U == "FR_v2":
                    pool = pool_fr_v2(fr_thin, hs)
                else:
                    pool = pool_fr_test_train()
                f = RCF.rc_features(rows, pool)
                assert f.height == rows.height and f["rc_max_oth"].null_count() == 0
                d = density_row(f)
                r.nums[f"{U}_n_oth"] = d["n_oth"]
                r.nums[f"{U}_sh_mo05"] = d["sh_mo05"]
                parts.append(f)
                del pool
            f = pl.concat(parts)
            assert f.select(K).equals(keys.select(K)), "row order differs from s2_keys"
            C.write_atomic(f, path)
            r.nums["rows"] = f.height
            r.outs.append(C.rel(path))
            C.res_set(["feats", path.stem], dict(r.nums))
    for tag in ("FR_v2", "FR_b1"):
        rows = val_rows(tag)
        for frac in eval_fracs:
            path = V6 / f"rc_val_{tag}_{C.ftag(frac)}.parquet"
            if path.exists() and not force:
                continue
            with C.Run(f"[v6] rc features [{tag} val rows, training claimants thinned {frac:.0%}, hash seed "
                       f"{C.EVAL_SEED}]") as r:
                pool = pool_fr_v2(frac, C.EVAL_SEED) if tag == "FR_v2" else pool_fr_b1(frac, C.EVAL_SEED)
                f = RCF.rc_features(rows, pool)
                assert f.height == rows.height and f["rc_max_oth"].null_count() == 0
                C.write_atomic(f, path)
                r.nums.update(rows=f.height, **{k: v for k, v in density_row(f).items() if k != "rows"})
                r.outs.append(C.rel(path))
    rows = pl.read_parquet(p1_path("realval"), columns=[*K, "universe", "p"]).filter(pl.col("p") >= P_FLOOR).select(
        "universe", *K, pl.col("p").cast(pl.Float64))
    for frac in eval_fracs:
        path = V6 / f"rc_val_real_{C.ftag(frac)}.parquet"
        if path.exists() and not force:
            continue
        with C.Run(f"[v6] rc features [REAL val rows, training claimants thinned {frac:.0%}, hash seed {C.EVAL_SEED}]") as r:
            parts = [RCF.rc_features(rows.filter(pl.col("universe") == U), pool_real(U, frac, C.EVAL_SEED))
                     for U in C.REAL_U]
            f = pl.concat(parts)
            assert f.height == rows.height and f["rc_max_oth"].null_count() == 0
            C.write_atomic(f, path)
            r.nums.update(rows=f.height, **{k: v for k, v in density_row(f).items() if k != "rows"})
            r.outs.append(C.rel(path))
    for what, pool_fn in (("", test_pool), ("_oofpool", pool_fr_test_train)):
        path = V6 / f"rc_test_France{what}.parquet"
        if path.exists() and not force:
            continue
        with C.Run(f"[v6] rc features [test France{what}]: claimant pool = ALL test France S1 "
                   f"({'v6 full-model p1' if not what else 'OOF-like p'})") as r:
            tp = pool_fn()
            f = RCF.rc_features(tp, tp)
            assert f.height == tp.height and f["rc_max_oth"].null_count() == 0 and int((f["rc_n_oth"] < 0).sum()) == 0
            C.write_atomic(f, path)
            s2 = f.join(tp.filter(pl.col("p") >= P_FLOOR).select(K), on=K, how="semi")
            r.nums.update(pairs=f.height, s2_rows=s2.height, **{k: v for k, v in density_row(s2).items() if k != "rows"})
            r.outs.append(C.rel(path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--fr-thin", type=float, default=C.FR_THIN)
    ap.add_argument("--real-thin", type=float, default=C.REAL_THIN)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--eval-fracs", default="0,0.3,0.5")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.stage == "p1":
        stage_p1()
    elif a.stage == "density":
        stage_density()
    elif a.stage == "feats":
        stage_feats(a.real_thin, a.fr_thin, [int(s) for s in a.seeds.split(",")],
                    [float(x) for x in a.eval_fracs.split(",")], a.force)
    elif a.stage == "all":
        stage_p1()
        stage_density()
        stage_feats(a.real_thin, a.fr_thin, [int(s) for s in a.seeds.split(",")],
                    [float(x) for x in a.eval_fracs.split(",")], a.force)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
