"""cf step T: dump the kept-pair feature table of the US/India test path (= baseline_v11.stage_predict_test with
cached blocking, pruner_full, keep rule thr 0.01 cap 10; the 76 stage-1 features incl. ce2/cexl attached from the
op's restricted extras) -> data_cache/t01/cf/test_rows_<C>.parquet (s1_id, rec_id, 76 features, pp, rk_pp, p1 of
s1_full).  Check: kept set + p1 identical to data_cache/t01/op_t01full_ce2x/pred_test_<C>.parquet.

  python -m src.cf.testdump US   |   python -m src.cf.testdump India
"""
from __future__ import annotations

from src.cf import common as CC  # noqa: I001

import gc  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import polars as pl  # noqa: E402

C = CC.C
K = CC.K


def dump(ctry: str):
    import lightgbm as lgb
    out = CC.CF / f"test_rows_{ctry}.parquet"
    xps = [CC.ORIG_RC / f"extra{i}_test_{ctry}.parquet" for i in range(2)]
    V12F = C.configure_v12f(extras=True, extra_paths=xps)
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    PR, XF = V11.PR, V11.XF
    pr_m = lgb.Booster(model_file=str(CC.P / "pruner_full.txt"))
    m1 = lgb.Booster(model_file=str(CC.ORIG_D / "s1_full.txt"))
    L2 = m1.feature_name()
    assert L2 == list(V11.L2_FEATS), "stage-1 features differ"
    with CC.Step(f"testdump {ctry}: cached blocking -> context -> pruner -> keep (0.01, cap 10) -> 76 features") as st:
        tm = {}
        cand = pl.read_parquet(V.V1 / f"cand_test_{ctry}.parquet")
        s1, pool = V.frames_test(ctry)
        s1 = PR.attach_keys(s1, "test", ("s1",))
        pool = PR.attach_keys(pool, "test", ("s2", "s3"))
        c = V.build_context(cand, s1, pool)
        del cand
        gc.collect()
        kc = V11.prune_context(c, s1, pool, pr_m, C.THR, tm)
        del c
        gc.collect()
        xs1, xpool = XF.prepare(*XF.load_test_frames(ctry))
        outs = []
        for i, cc in enumerate(V.query_chunks(kc, 60_000)):
            t0 = time.time()
            F = V.featurize(cc, s1, pool, xs1, xpool)
            o = F.select(*K, *L2).with_columns(pp=cc["pp"], rk_pp=cc["rk_pp"],
                                               p1=pl.Series(V.predict_np(m1, V.to_matrix(F, L2)), dtype=pl.Float64))
            outs.append(o)
            CC.say(f"  chunk {i}: {o.height:,} rows {time.time() - t0:.0f}s")
            del F, o
            gc.collect()
        df = pl.concat(outs)
        df.write_parquet(out)
        ref = pl.read_parquet(CC.ORIG_D / f"pred_test_{ctry}.parquet", columns=[*K, "p1"])
        j = df.select(*K, "p1").join(ref, on=K, how="full", coalesce=True, suffix="_ref")
        chk = dict(rows=df.height, ref_rows=ref.height, only_one=int(j["p1"].is_null().sum() + j["p1_ref"].is_null().sum()),
                   p1_maxabs=float((j["p1"] - j["p1_ref"]).abs().max()))
        CC.res_set(["testdump", ctry], chk)
        CC.log(f"testdump {ctry} check {chk}")
        assert chk["only_one"] == 0 and chk["p1_maxabs"] < 1e-9, chk


if __name__ == "__main__":
    for c in sys.argv[1].split(","):
        dump(c)
