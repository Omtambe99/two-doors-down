"""France v5, step 1: v4's stage-1 p for every claimant pool, the stage-2 row keys, the density check and the rc
features (src/v1/rc_features.py definitions) of every row set.

  python -m src.france.v5_rc p1          # v4 full-model stage-1 p: real val fold 0 (t03 kept rows), FR_v2 fold 0,
                                         # FR_b1 all folds -> data_cache/fr/v5/p1_*.parquet (+ reproduction checks)
  python -m src.france.v5_rc s2keys      # v4's stage-2 training rows recomputed WITH rec_id (= v4_train's code path);
                                         # every column checked equal to model_v4/s2_train.parquet -> s2_keys.parquet
  python -m src.france.v5_rc density     # other claimants per stage-2 row: test France vs synthetic val / training rows
                                         # at 0..60% thinning -> the France thinning that matches test France
  python -m src.france.v5_rc feats [--real-thin R] [--fr-thin F] [--seeds 0,1] [--eval-fracs 0,0.3,0.5]
                                         # rc features: training rows (real at R, FR_v2 at F; default 0 / 0 = matched to
                                         # test France, which is denser than every training pool at 0%), FR_v2 / FR_b1 /
                                         # real val rows at the eval fractions (hash seed 3), test France (all test S1)
Stage-1 p used (label-free):
  training queries (real folds 1-4, FR_v2 folds 1-4)  v4 OOF p (model_v4/oof.parquet)
  real val fold 0, FR_v2 fold 0                        v4 full model (never trained on them)
  FR_b1 (all folds)                                    v4 full model (v4 never trained on FR_b1)
  test France                                          v4 full-model p1 (data_cache/fr/v4/pred_test_France_v4.parquet)
Thinning = rc_features.thin_keep: keep(s1) <=> hash(s1_id, seed) % 1000 >= round(frac*1000); only training-role
claimants are thinned (real / FR_v2 folds 1-4, FR_b1 folds 1-4); fold-0 claimants and test are never thinned.
"""
from __future__ import annotations

from src.france import v5_common as C  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.v1 import rc_features as RCF  # noqa: E402

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

C.repoint()
K = C.K
RC_FEATS = RCF.RC_FEATS
V5 = C.V5
P_FLOOR = 0.001
THIN_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def p1_path(what: str):
    return V5 / f"p1_{what}.parquet"


# ---------------------------------------------------------------------------------------------------------------------
def stage_p1():
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    m1, _, L2, _ = C.load_v4_models()
    if not p1_path("realval").exists():
        with C.Run("[v5] p1 real val fold 0: v4 full-model stage-1 p on the t03 kept val rows (sub1_sim + cexl = mean "
                   "of A and B), = v4_train.score_real_val's stage-1 step") as r:
            keys = VF.name_keys("train")
            va = V11.load_op_rows("t03", "val", V.L2_FEATS)
            va = C.C4.attach_cx(VF.attach(va, "train", keys), C.C4.cx_table("real"))
            p = V.predict_np(m1, V.to_matrix(va, L2))
            out = va.select(*K, "y", "universe", "country", "sub").with_columns(p=pl.Series(p, dtype=pl.Float64))
            C.write_atomic(out, p1_path("realval"))
            r.nums.update(rows=out.height, s1=out["s1_id"].n_unique(), s2_rows=int((out["p"] >= P_FLOOR).sum()),
                          universes=str(sorted(out["universe"].unique().to_list())))
            # check: v4's saved real-val final scores = p1 * 1e-3 where not rescored
            sv = pl.read_parquet(C.M4 / "realval_scores.parquet", columns=[*K, "p"])
            j = out.filter(pl.col("p") < P_FLOOR).join(sv, on=K, how="inner", suffix="_v4")
            r.nums["check_rows"] = j.height
            r.nums["check_maxabs_p1x1e-3"] = float((j["p"] * 1e-3 - j["p_v4"]).abs().max())
            assert r.nums["check_maxabs_p1x1e-3"] < 1e-12, r.nums
            r.outs.append(C.rel(p1_path("realval")))
            del va, keys, out
            gc.collect()
    for tag, flt, what in (("FR_v2", pl.col("fold") == 0, "FR_v2_val"), ("FR_b1", pl.lit(True), "FR_b1_all")):
        if p1_path(what).exists():
            continue
        with C.Run(f"[v5] p1 {what}: v4 full-model stage-1 p on the synthetic {tag} kept rows "
                   f"({'fold 0' if tag == 'FR_v2' else 'all folds'}; sub1_sim + cexl of cexl_syn_{tag})") as r:
            cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
            x = pl.scan_parquet(C.syn_dir(tag) / "rows.parquet").filter(flt).select(K + ["y", "fold"] + cols).collect()
            x = C.C4.attach_cx(VF.attach(x, tag), C.C4.cx_table(tag))
            p = V.predict_np(m1, V.to_matrix(x, L2))
            out = x.select(*K, "y", "fold").with_columns(universe=pl.lit(tag), p=pl.Series(p, dtype=pl.Float64))
            C.write_atomic(out, p1_path(what))
            r.nums.update(rows=out.height, s1=out["s1_id"].n_unique(), s2_rows=int((out["p"] >= P_FLOOR).sum()))
            sv = pl.read_parquet(C.M4 / f"synval_scores_{tag}.parquet", columns=[*K, "p"])
            j = out.filter((pl.col("fold") == 0) & (pl.col("p") < P_FLOOR)).join(sv, on=K, how="inner", suffix="_v4")
            r.nums["check_rows"] = j.height
            r.nums["check_maxabs_p1x1e-3"] = float((j["p"] * 1e-3 - j["p_v4"]).abs().max())
            r.nums["check_all_val_rows_in_v4"] = out.filter(pl.col("fold") == 0).join(sv, on=K, how="anti").height == 0
            assert r.nums["check_maxabs_p1x1e-3"] < 1e-12 and r.nums["check_all_val_rows_in_v4"], r.nums
            r.outs.append(C.rel(p1_path(what)))
            del x, out
            gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
def stage_s2keys():
    """v4's stage-2 training rows (model_v4/s2_train.parquet has no rec_id) recomputed with v4_train's code path;
    every stage-2 column must equal v4's file row by row."""
    import src.baseline_v1 as V
    from src.v1 import stage2 as S2
    out_path = V5 / "s2_keys.parquet"
    if out_path.exists():
        C.say("s2keys: done already")
        return
    _, _, _, L3 = C.load_v4_models()
    L2v, L3v, cols = C.C4.feats()
    assert L3v == L3, "v4 stage-2 feature list differs"
    with C.Run("[v5] stage-2 training row keys: v4_train stage-2 feature step recomputed (OOF p >= P_FLOOR per real "
               "universe / FR_v2), every column compared with model_v4/s2_train.parquet") as r:
        oof = pl.read_parquet(C.M4 / "oof.parquet")
        keys_out, off, ndiff_total = [], 0, 0
        for U in list(C.REAL_U) + ["FR_v2"]:
            k = oof.filter((pl.col("universe") == U) & (pl.col("p") >= V.P_FLOOR)).select(*K, "y", "fold", "tag", "p")
            tu = pl.scan_parquet(C.TR_ROWS_V4).filter(pl.col("universe") == U).select(K + cols + C.CX_FEATS).collect()
            x = k.join(tu, on=K, how="left")
            del tu
            assert x["cexl"].null_count() == 0
            recs = V.load_recs("train", x["rec_id"]) if U in C.REAL_U else C.SP.load_syn_recs(U, x["rec_id"])
            f = S2.s2_features(V.s2_input(x), recs)
            del x, recs
            ref = pl.scan_parquet(C.M4 / "s2_train.parquet").slice(off, f.height).collect()
            assert ref.height == f.height, (U, ref.height, f.height)
            nd = 0
            for c in ["s1_id", "y", "tag"] + L3:
                a, b = f[c], ref[c]
                if a.dtype != b.dtype:
                    a, b = a.cast(pl.Float64), b.cast(pl.Float64)
                eq = (a == b) | (a.is_null() & b.is_null())
                if a.dtype in (pl.Float32, pl.Float64):
                    eq = eq | (a.is_nan() & b.is_nan())
                nd += int((~eq.fill_null(False)).sum())
            r.nums[f"{U}_rows"] = f.height
            r.nums[f"{U}_cells_differ"] = nd
            ndiff_total += nd
            keys_out.append(f.select(*K, "y", universe=pl.lit(U), p=pl.col("p").cast(pl.Float64)))
            off += f.height
            C.say(f"s2keys {U}: {f.height:,} rows, {nd} cells differ")
            del f, ref
            gc.collect()
        n_ref = pl.scan_parquet(C.M4 / "s2_train.parquet").select(pl.len()).collect().item()
        assert off == n_ref, (off, n_ref)
        assert ndiff_total == 0, f"{ndiff_total} cells differ from v4's s2_train"
        kk = pl.concat(keys_out)
        C.write_atomic(kk, out_path)
        r.nums.update(rows=kk.height, rows_v4=n_ref, cells_differ=ndiff_total)
        r.outs.append(C.rel(out_path))


# ---------------------------------------------------------------------------------------------------------------------
# pools
# ---------------------------------------------------------------------------------------------------------------------
def _thin(df: pl.DataFrame, frac: float, seed: int) -> pl.DataFrame:
    if frac <= 0:
        return df
    return df.join(RCF.thin_keep(df.select("s1_id"), frac, seed), on="s1_id", how="semi")


def oof_pool(universe: str) -> pl.DataFrame:
    return pl.read_parquet(C.M4 / "oof.parquet", columns=[*K, "universe", "p"]).filter(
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


def test_pool() -> pl.DataFrame:
    return pl.read_parquet(C.V4 / "pred_test_France_v4.parquet", columns=[*K, "p1"]).select(
        universe=pl.lit("FR_test"), s1_id="s1_id", rec_id="rec_id", p=pl.col("p1").cast(pl.Float64))


def val_rows(tag: str) -> pl.DataFrame:
    """Stage-2 rows (p1 >= P_FLOOR) of the synthetic val fold 0: universe, s1_id, rec_id, p."""
    what = "FR_v2_val" if tag == "FR_v2" else "FR_b1_all"
    return pl.read_parquet(p1_path(what), columns=[*K, "universe", "fold", "p"]).filter(
        (pl.col("fold") == 0) & (pl.col("p") >= P_FLOOR)).select("universe", *K, "p")


def density_row(f: pl.DataFrame) -> dict:
    return dict(rows=f.height, n_oth=float(f["rc_n_oth"].cast(pl.Float64).mean()),
                sh_noth0=float((f["rc_n_oth"] == 0).mean()), sh_mo05=float((f["rc_max_oth"] >= 0.5).mean()),
                n05_oth=float(f["rc_n05_oth"].cast(pl.Float64).mean()),
                n001_oth=float(f["rc_n001_oth"].cast(pl.Float64).mean()))


def stage_density():
    with C.Run("[v5] density: other claimants per stage-2 row (v4 stage-1 p) of test France (all test S1) vs synthetic "
               f"FR_v2 / FR_b1 val rows and FR_v2 / real training rows at thinning {THIN_GRID}") as r:
        out: dict = {}
        tp = test_pool()
        trows = tp.filter(pl.col("p") >= P_FLOOR)
        out["test_France"] = density_row(RCF.rc_features(trows, tp))
        out["test_France"]["s1"] = tp["s1_id"].n_unique()
        out["test_France"]["pairs"] = tp.height
        C.say("test France", out["test_France"])
        keys = pl.read_parquet(V5 / "s2_keys.parquet", columns=[*K, "universe", "p"])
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
        # thinning that matches test France (linear interpolation of n_oth on the grid)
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
                r.nums[f"{k}_sh_mo05"] = v["sh_mo05"]
        r.nums.update({f"match_{k}": v for k, v in out["match"].items()})
        print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
def train_rc_path(seed: int, real_thin: float, fr_thin: float):
    return V5 / f"rc_train_s{seed}_r{C.ftag(real_thin)}_f{C.ftag(fr_thin)}.parquet"


def stage_feats(real_thin: float, fr_thin: float, seeds: list[int], eval_fracs: list[float], force: bool = False):
    keys = pl.read_parquet(V5 / "s2_keys.parquet", columns=[*K, "universe", "p"])
    for seed in seeds:
        path = train_rc_path(seed, real_thin, fr_thin)
        if path.exists() and not force:
            C.say(f"{path.name}: done already")
            continue
        hs = C.TRAIN_SEEDS[seed]
        with C.Run(f"[v5] rc features [training rows, seed {seed}]: real US_A/US_B/IN pool = v4 OOF p of the training "
                   f"queries thinned {real_thin:.0%} + val fold-0 full-model p; FR_v2 pool = v4 OOF p of folds 1-4 "
                   f"thinned {fr_thin:.0%} + fold-0 full-model p (hash seed {hs})") as r:
            parts = []
            for U in list(C.REAL_U) + ["FR_v2"]:
                rows = keys.filter(pl.col("universe") == U)
                pool = pool_real(U, real_thin, hs) if U in C.REAL_U else pool_fr_v2(fr_thin, hs)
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
            path = V5 / f"rc_val_{tag}_{C.ftag(frac)}.parquet"
            if path.exists() and not force:
                continue
            with C.Run(f"[v5] rc features [{tag} val rows, training claimants thinned {frac:.0%}, hash seed "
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
        path = V5 / f"rc_val_real_{C.ftag(frac)}.parquet"
        if path.exists() and not force:
            continue
        with C.Run(f"[v5] rc features [REAL val rows, training claimants thinned {frac:.0%}, hash seed {C.EVAL_SEED}]: "
                   f"pool = v4 OOF p of the training queries + v4 full-model p of the val queries") as r:
            parts = []
            for U in C.REAL_U:
                parts.append(RCF.rc_features(rows.filter(pl.col("universe") == U), pool_real(U, frac, C.EVAL_SEED)))
            f = pl.concat(parts)
            assert f.height == rows.height and f["rc_max_oth"].null_count() == 0
            C.write_atomic(f, path)
            r.nums.update(rows=f.height, **{k: v for k, v in density_row(f).items() if k != "rows"})
            r.outs.append(C.rel(path))
    path = V5 / "rc_test_France.parquet"
    if not path.exists() or force:
        with C.Run("[v5] rc features [test France]: claimant pool = ALL test France S1 (v4 full-model p1)") as r:
            tp = test_pool()
            f = RCF.rc_features(tp, tp)
            assert f.height == tp.height and f["rc_max_oth"].null_count() == 0 and int((f["rc_n_oth"] < 0).sum()) == 0
            C.write_atomic(f, path)
            s2 = f.join(tp.filter(pl.col("p") >= P_FLOOR).select(K), on=K, how="semi")
            r.nums.update(pairs=f.height, s2_rows=s2.height, **{k: v for k, v in density_row(s2).items() if k != "rows"})
            r.outs.append(C.rel(path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--fr-thin", type=float, default=0.0)
    ap.add_argument("--real-thin", type=float, default=0.0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--eval-fracs", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.stage == "p1":
        stage_p1()
    elif a.stage == "s2keys":
        stage_s2keys()
    elif a.stage == "density":
        stage_density()
    elif a.stage == "feats":
        ev = [float(x) for x in a.eval_fracs.split(",")] if a.eval_fracs else [0.0, 0.3, 0.5]
        stage_feats(a.real_thin, a.fr_thin, [int(s) for s in a.seeds.split(",")], ev, a.force)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
