"""t01 chain, step 3: the test path at thr 0.01 for US and India (France stays as in file 25).

  python -m src.v1.t01_x_test predict                  # one subprocess per country: predict_one
  python -m src.v1.t01_x_test testfeats,test,testcheck # rc test features, rc test pass (one subprocess per country),
                                                       # rc_run's test checks

predict_one --country C
  baseline_v11.stage_predict_test(op t01full_ce2x, cached blocking) = the production featurization: A1 candidate union
  of the country -> build_context over all pairs -> cheap flags -> pruner_full -> keep rule (top-1 always, pp >= 0.01,
  cap 10) -> 72 pair features (+ ce2 / cexl attached by (s1_id, rec_id)) -> stage 1 -> stage-2 features + stage 2 on
  p >= 0.001.  Output data_cache/t01/op_t01full_ce2x/pred_test_<C>.parquet.  Checks (asserted outside smoke): the kept
  set == the t03 pairs (output_v11 candidates) + data_cache/t01/extra_pairs_test.parquet of the country (the pp of
  TRANSFERSAHIL5 came from this same path, 13_recall_t01.md section 3.5), <= 10 per S1, every S1 of the country, every
  kept pair has ce2 and cexl (the extras restricted to the country are written to
  data_cache/t01/rc_op_t01full_ce2x/extra{i}_test_<C>.parquet, the files rc_run's test pass reads).
testfeats  rc features of every kept test pair from ALL test S1 of the country (rc_run.stage_testfeats logic).
test_one   rc_run.stage_test_one with this op's configuration: the same production path with the stage-2 rows extended
           by the rc features and the two rc stage-2 models; then rc_run.test_checks (kept pairs + p1 identical to
           predict_one's file, the op's own stage 2 reproduces its p2, no stage-2 row without rc features, written p2 =
           mean of the seed models).  Output data_cache/t01/rc_op_t01full_ce2x/test/pred_test_<C>.parquet.
Smoke: both passes run on the same sampled test S1 (t01_x_common.install_smoke_test_patches); identity checks between
the two passes still hold, the kept-set identity vs t03 + extras is reported only.
"""
from __future__ import annotations

from src.v1 import t01_x_common as C  # noqa: I001  (thread env first)

import argparse  # noqa: E402
import gc  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

K = C.K
say = C.say


def restricted_extras(ctry: str, keys: pl.DataFrame) -> list[str]:
    """The op's extra feature tables restricted to the country's t01 pairs (rc_run's extra{i}_test_<ctry> files)."""
    xps = []
    for i, ep in enumerate(C.EXTRAS):
        xp = C.RCD / f"extra{i}_test_{ctry}.parquet"
        if not xp.exists():
            ex = pl.read_parquet(ep).join(keys, on=K, how="semi")
            if not C.SMOKE:
                assert ex.height == keys.height, (str(ep), ex.height, keys.height)
            ex.write_parquet(xp)
            del ex
            gc.collect()
        xps.append(str(xp))
    return xps


def country_s1(ctry: str) -> int:
    if C.SMOKE:
        return C.smoke_test_ids(ctry).height
    return pl.read_parquet(C.CACHE / "test_s1.parquet", columns=["country"]).filter(pl.col("country") == ctry).height


def check_predict(ctry: str, keys_exp: pl.DataFrame, xps: list[str]):
    out = C.D / f"pred_test_{ctry}.parquet"
    with C.Run(f"test [{ctry}] kept-set check: pairs == t03 pairs + t01 extras, <= {C.CAP} per S1, every S1 of the "
               f"country, every kept pair has ce2 + cexl") as r:
        pt = pl.read_parquet(out, columns=[*K, "p1", "p2", "p", "pp", "rk_pp"])
        keys = pt.select(K)
        per = keys.group_by("s1_id").len()
        n_s1 = country_s1(ctry)
        xk = C.extra_test_keys(ctry)
        r.nums.update(pairs=keys.height, pairs_expected=keys_exp.height,
                      only_new=keys.join(keys_exp, on=K, how="anti").height,
                      only_expected=keys_exp.join(keys, on=K, how="anti").height,
                      dup_pairs=keys.height - keys.unique().height, s1=per.height, s1_country=n_s1,
                      max_per_s1=int(per["len"].max()), cands_per_s1=keys.height / n_s1,
                      extra_pairs_kept=keys.join(xk, on=K, how="semi").height, extra_pairs_country=xk.height,
                      p1_nan=int(pt["p1"].is_nan().sum()), p_null=int(pt["p"].null_count()),
                      rescored_s2=int(pt["p2"].is_not_null().sum()), pp_min=float(pt["pp"].min()),
                      **{f"no_extra{i}": keys.join(pl.read_parquet(xp, columns=K), on=K, how="anti").height
                         for i, xp in enumerate(xps)})
        ok = bool(r.nums["only_new"] == 0 and r.nums["only_expected"] == 0 and r.nums["dup_pairs"] == 0 and
                  r.nums["s1"] == n_s1 and r.nums["max_per_s1"] <= C.CAP and r.nums["p1_nan"] == 0 and
                  r.nums["p_null"] == 0 and all(r.nums[f"no_extra{i}"] == 0 for i in range(len(xps))))
        r.nums["checks_ok"] = ok
        r.outs.append(C.rel(out))
        C.res_set(["test", "predict", ctry], dict(r.nums))
        if C.SMOKE:
            say(f"[smoke] {ctry}: kept-set identity vs t03 + extras not enforced on a sample "
                f"(only_new {r.nums['only_new']}, only_expected {r.nums['only_expected']})")
        else:
            assert ok, r.nums


def predict_one(ctry: str):
    import src.baseline_v11 as V11
    keys_exp = C.expected_test_keys(ctry)
    xps = restricted_extras(ctry, keys_exp)
    C.configure_v12f(extras=True, extra_paths=[Path(x) for x in xps])
    if C.SMOKE:
        C.install_smoke_test_patches()
    out = C.D / f"pred_test_{ctry}.parquet"
    if out.exists():
        out.unlink()
    V11.stage_predict_test(C.OP, "cached", [ctry])
    check_predict(ctry, keys_exp, xps)


def stage_predict():
    for ctry in C.COUNTRIES:
        if (C.D / f"pred_test_{ctry}.parquet").exists() and C.res_get(["test", "predict", ctry, "checks_ok"]):
            say(f"predict {ctry}: done already")
            continue
        cmd = [sys.executable, "-u", "-m", "src.v1.t01_x_test", "predict_one", "--country", ctry]
        say("run", " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(C.ROOT), env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        assert p.returncode == 0, f"predict {ctry} failed"


def stage_testfeats():
    RC = C.configure_rc()
    from src.v1 import rc_features as RCF
    for ctry in C.COUNTRIES:
        path = RC.RC / f"rc_test_{ctry}.parquet"
        if path.exists():
            say(f"rc test features {ctry}: done already")
            continue
        with RC.Run(f"rc features [test {ctry}]: claimant pool = ALL test S1 of {ctry} (full-model stage-1 p1 of "
                    f"{C.rel(C.D)})") as r:
            t = pl.read_parquet(C.D / f"pred_test_{ctry}.parquet", columns=[*K, "p1"]).select(
                *K, universe=pl.lit(ctry), p=pl.col("p1"))
            f = RCF.rc_features(t, t)
            assert f.height == t.height and f["rc_max_oth"].null_count() == 0 and int((f["rc_n_oth"] < 0).sum()) == 0
            f.write_parquet(path)
            s2rows = f.join(t.filter(pl.col("p") >= RC.P_FLOOR).select(K), on=K, how="semi")
            d = RC.density(s2rows.with_columns(c=pl.lit(ctry)), "c").row(0, named=True)
            r.nums.update(pairs=f.height, s1=t["s1_id"].n_unique(), s2_rows=s2rows.height, n_oth=d["n_oth"],
                          sh_mo05=d["sh_mo05"], sh_noth0=d["sh_noth0"])
            r.outs.append(C.rel(path))
            RC.res_set(["feats", f"test_{ctry}"], dict(r.nums))


def test_one(ctry: str):
    """= rc_run.stage_test_one for this op (its variant() assertion needs a t03full_* op name)."""
    import lightgbm as lgb
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.v1 import stage2 as S2
    RC = C.configure_rc()
    xps = restricted_extras(ctry, C.expected_test_keys(ctry))
    V12F = C.configure_v12f(extras=True, extra_paths=[Path(x) for x in xps])
    if C.SMOKE:
        C.install_smoke_test_patches()
    V11.Run = RC.Run
    fb = RC.base_features()
    feats = fb + RC.RC_FEATS
    m1 = lgb.Booster(model_file=str(C.D / "s1_full.txt"))
    assert m1.feature_name() == list(V11.L2_FEATS), "stage-1 features differ"
    assert list(V11.L3_FEATS) == fb, "stage-2 features differ"
    V11.L3_FEATS = feats
    m2_old = lgb.Booster(model_file=str(C.D / "s2_model.txt"))
    m2s = [lgb.Booster(model_file=str(RC.RC / f"s2rc_model_s{s}.txt")) for s in RC.SEEDS]
    for m in m2s:
        assert m.feature_name() == feats
    m2_new = V12F._Bag(m2s) if len(m2s) > 1 else m2s[0]
    rct = pl.read_parquet(RC.RC / f"rc_test_{ctry}.parquet")
    stash, chk = [], {"rc_null": 0}
    orig = S2.s2_features

    def s2_features_rc(pairs, recs, *a, **kw):
        f = orig(pairs, recs, *a, **kw)
        f = f.join(rct, on=K, how="left", maintain_order="left")
        chk["rc_null"] += int(f["rc_max_oth"].null_count())
        Xo = V.to_matrix(f, fb)
        Xn = V.to_matrix(f, feats)
        stash.append(f.select(*K, p2_old=pl.Series(V.predict_np(m2_old, Xo)),
                              **{f"p2_s{s}": pl.Series(V.predict_np(m, Xn)) for s, m in zip(RC.SEEDS, m2s)}))
        return f

    S2.s2_features = s2_features_rc
    pr = lgb.Booster(model_file=str(C.P / "pruner_full.txt"))
    V11._models = lambda op: (pr, m1, m2_new)
    op_rc = f"{C.OP}_rc"
    V11.OPS[op_rc] = C.THR
    V12F._OPDIRS[op_rc] = RC.test_dir()
    RC.test_dir().mkdir(parents=True, exist_ok=True)
    out = RC.test_dir() / f"pred_test_{ctry}.parquet"
    if out.exists():
        out.unlink()
    V11.stage_predict_test(op_rc, "cached", [ctry])
    S2.s2_features = orig
    pl.concat(stash).write_parquet(RC.test_dir() / f"p2seeds_test_{ctry}.parquet")
    RC.test_checks(ctry, chk["rc_null"])


def stage_test():
    RC = C.configure_rc()
    for ctry in C.COUNTRIES:
        if (RC.test_dir() / f"pred_test_{ctry}.parquet").exists() and RC.res_get(["test", ctry, "checks_ok"]):
            say(f"rc test {ctry}: done already")
            continue
        cmd = [sys.executable, "-u", "-m", "src.v1.t01_x_test", "test_one", "--country", ctry]
        say("run", " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(C.ROOT), env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        assert p.returncode == 0, f"rc test {ctry} failed"


def stage_testcheck():
    RC = C.configure_rc()
    for ctry in C.COUNTRIES:
        RC.test_checks(ctry)


STAGES = {"predict": stage_predict, "testfeats": stage_testfeats, "test": stage_test, "testcheck": stage_testcheck}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages")
    ap.add_argument("--country", default="US")
    a = ap.parse_args()
    for st in a.stages.split(","):
        if st == "predict_one":
            predict_one(a.country)
        elif st == "test_one":
            test_one(a.country)
        else:
            STAGES[st]()
        gc.collect()
    say(f"process peak RSS {C.rss_gb():.1f} GB")
