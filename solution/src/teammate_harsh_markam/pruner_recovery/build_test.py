"""B1 test path (same code / models as validation).

Per country c in (US, India):
  pp_test_<c>.parquet (teammate): every union pair with pp >= 0.003 + every kept pair (s1_id, rec_id, pp, rk_pp)
  pred_test_<c>.parquet         : the kept set with the teammate's p
  cand_test_<c>.parquet         : the full blocking union (only for n_union)
Steps:
  1. extras = pp_test rows not in pred_test, pp >= 0.003, + context (build_extras.context, visible rows only)
  2. text features (feats.fuzzy, s1text.test_feats, f4feats on split 'test')
  3. text-only filter rec_noce_0.txt: keep rn >= 0.05  -> xt_test_<c>.parquet (the NEW candidates)
  4. (GPU, score_ce_test.py) MiniLM model_fold1 + model_fold2 logits -> ce_test_<c>.parquet
  5. rp = mean over 5 bags (rec_ce_cv_{0..4}) x 2 CE models -> rp_test_<c>.parquet
  python build_test.py feats | score
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import argparse
import os
import sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
sys.path.insert(0, _TM_ROOT + "/ber_stage3")
sys.path.insert(0, _TM_ROOT + "/recovery/B1")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import build_extras as BE  # noqa: E402
import f4feats  # noqa: E402
import s1text  # noqa: E402
from feats import fuzzy  # noqa: E402

B1 = _TM_ROOT + "/recovery/B1/"
D = _TM_ROOT + "/ber_stage3/data/"
OPD = D + "op_ce2x_rc/"
K = ["s1_id", "rec_id"]
RN_THR = 0.2   # package: the rn >= 0.2 cut of rec_cut.py applied BEFORE the cross-encoder (was 0.05; decisions identical, see README)


def step_feats():
    for c in ("US", "India"):
        u = pl.read_parquet(D + f"prepruner/pp_test/pp_test_{c}.parquet", columns=K + ["pp", "rk_pp"])
        nu = BE.union_sizes(pl.read_parquet(D + f"prepruner/pre_pruner_test/cand_test_{c}.parquet", columns=["s1_id"]))
        kept = pl.read_parquet(OPD + f"pred_test_{c}.parquet", columns=K)
        u = u.join(kept.with_columns(kept=pl.lit(True)), on=K, how="left").with_columns(pl.col("kept").fill_null(False))
        assert u["kept"].sum() == kept.height, "kept set not inside the pp file"
        assert u.select(K).is_duplicated().sum() == 0
        # rk_pp in the file = rank over the full union (pp desc, rec_id asc); for pp >= 0.003 it equals the visible rank
        chk = u.sort(["s1_id", "pp", "rec_id"], descending=[False, True, False]).with_columns(
            rk2=(pl.int_range(pl.len()).over("s1_id") + 1).cast(pl.Int16))
        print(c, "rk_pp != visible rank (pp>=0.003 rows):",
              chk.filter((pl.col("rk2") != pl.col("rk_pp")) & (pl.col("pp") >= BE.THR)).height, flush=True)
        # the visible rows must be a subset of the union; n_union >= visible rows
        vis = u.group_by("s1_id").len("nv").join(nu, on="s1_id", how="left")
        assert vis["n_union"].null_count() == 0 and (vis["nv"] <= vis["n_union"]).all()
        print(c, "S1s", nu.height, "union", int(nu["n_union"].sum()), "visible", u.height, "kept", kept.height,
              "pp<0.003 visible", u.filter(pl.col("pp") < BE.THR).height, "(all kept:",
              bool(u.filter(pl.col("pp") < BE.THR)["kept"].all()), ")", flush=True)
        ex = BE.context(u, nu).with_columns(is_in=pl.lit(1 if c == "India" else 0, pl.Int8))
        del u, chk
        f = s1text.test_feats(ex.select(K), c)
        g = f4feats.build(ex.select(K), "test")
        g = f4feats.add_anum(g, "test")
        g = f4feats.add_extra(g, "test")
        g = f4feats.add_df(g, "test")
        z = fuzzy(ex.select(K), "test")
        x = ex.join(f, on=K, how="left").join(g, on=K, how="left").join(z, on=K, how="left")
        assert x.height == ex.height
        b = lgb.Booster(model_file=B1 + "rec_noce_0.txt")
        fn = b.feature_name()
        rn = b.predict(x.select(fn).to_numpy().astype(np.float32))
        x = x.with_columns(rn=pl.Series(rn))
        ns1 = nu.height
        print(f"{c}: extras {x.height:,} (+{x.height / ns1:.3f}/S1 over {ns1:,} S1); rn>={RN_THR}: {(rn >= RN_THR).sum():,} "
              f"(+{(rn >= RN_THR).sum() / ns1:.4f}/S1)", flush=True)
        x.filter(pl.col("rn") >= RN_THR).write_parquet(B1 + f"xt_test_{c}.parquet")
        x.write_parquet(B1 + f"extras_all_test_{c}.parquet")


def step_score():
    for c in ("US", "India"):
        x = pl.read_parquet(B1 + f"xt_test_{c}.parquet").join(pl.read_parquet(B1 + f"ce_test_{c}.parquet"), on=K, how="left")
        assert x["ce1"].null_count() == 0 and x["ce2"].null_count() == 0
        rp = np.zeros(x.height)
        for i in range(5):
            b = lgb.Booster(model_file=B1 + f"rec_ce_cv_{i}.txt")
            fn = b.feature_name()
            for k in (1, 2):
                X = x.with_columns(ce=pl.col(f"ce{k}")).select(fn).to_numpy().astype(np.float32)
                rp += b.predict(X) / 10
        x.select(K + ["pp", "rn", "ce1", "ce2"]).with_columns(rp=pl.Series(rp)).write_parquet(B1 + f"rp_test_{c}.parquet")
        print(c, x.height, "scored; rp>=0.5:", int((rp >= 0.5).sum()), "rp>=0.75:", int((rp >= 0.75).sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["feats", "score"])
    a = ap.parse_args()
    step_feats() if a.step == "feats" else step_score()
