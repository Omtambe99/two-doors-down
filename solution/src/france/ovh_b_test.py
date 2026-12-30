"""France overhaul B: test-France pair features (cached once) and scoring with any stage-1 / stage-2 model pair.

  python -m src.france.ovh_b_test features            # v1.1 production path for France (fixed v1.1 blocking union
                                                      # data_cache/v1/cand_test_France.parquet, full context, real
                                                      # pruner t03, unpatched normalization) -> kept pairs with every
                                                      # matcher column -> data_cache/fr/ovh/b/test_France_rows.parquet;
                                                      # identity check vs op_t03/pred_test_France (v1.1 models)
  python -m src.france.ovh_b_test score --model <name> # model dir data_cache/fr/ovh/b/model_<name>/ (s1_full.txt,
                                                      # s2_model.txt) -> data_cache/fr/ovh/b/pred_test_France_<name>.parquet
The France candidate set is the v1.1 kept set (same blocking, same pruner, same inputs), so candidate_pairs.tsv of the
base submission stays valid for any variant built from these scores.
"""
from __future__ import annotations

import os

os.environ["OVH_THREADS"] = os.environ.get("OVH_THREADS", "12")

from src.france import ovh_b_common as BC  # noqa: E402,I001
from src.france import ovh_a_common as AC  # noqa: E402  (thread env for the v1 modules)

import argparse  # noqa: E402
import gc  # noqa: E402
import time  # noqa: E402

import polars as pl  # noqa: E402

import src.baseline_v1 as V  # noqa: E402
import src.baseline_v11 as V11  # noqa: E402
from src.v1 import features as XF  # noqa: E402
from src.v1 import stage2 as S2  # noqa: E402

ROWS = BC.BW / "test_France_rows.parquet"
COLS = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC + V.DIAG))


def france_recs() -> pl.DataFrame:
    inp = AC.load_france(raw=False)
    return (inp["npool"].select(pl.col("entity_id").alias("rec_id"), "name_latin", "addr_clean", "addr_tokens",
                                "house_number", "legal_form", "addr_numbers", "src").select(S2.REC_COLS)
            .with_columns(pl.col("name_latin", "addr_clean", "addr_tokens", "house_number", "legal_form",
                                 "addr_numbers").fill_null("")))


def stage_features():
    from src.france import ovh_a_rescore as AR
    with BC.Run("test France pair features: v1.1 production path (fixed v1.1 blocking union, full context, real "
                "pruner t03 cap 10, unpatched inputs) -> kept pairs with the 72 stage-1 + T1Q + DIAG columns; "
                "identity check with v1.1 models vs op_t03/pred_test_France") as r:
        tm: dict = {}
        inp, _ = AC.patched_france(())
        s1, pool, xs1, xpool, recs = AR.frames(inp)
        del inp
        pr_m, m1, m2 = V11._models("t03")
        cand = pl.read_parquet(AC.CACHE / "v1" / "cand_test_France.parquet")
        c = V.build_context(cand, s1, pool, {})
        del cand
        gc.collect()
        kc = AR.prune_chunked(c, s1, pool, pr_m, tm)
        r.nums.update(pairs_union=c.height, pairs_kept=kc.height)
        del c
        gc.collect()
        xs1, xpool = XF.prepare(xs1, xpool)
        rows, outs = [], []
        for i, cc in enumerate(V.query_chunks(kc, 30_000)):
            F = V.featurize(cc, s1, pool, xs1, xpool).with_columns(pp=cc["pp"], rk_pp=cc["rk_pp"])
            rows.append(F.select("s1_id", "rec_id", "pp", "rk_pp", *COLS))
            F = F.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(F, V.L2_FEATS)), dtype=pl.Float64))
            f2 = S2.s2_features(V.s2_input(F.filter(pl.col("p") >= V.P_FLOOR)), recs)
            f2 = f2.select("s1_id", "rec_id", p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, V.L3_FEATS))))
            outs.append(F.select("s1_id", "rec_id", p1="p").join(f2, on=["s1_id", "rec_id"], how="left",
                                                                maintain_order="left"))
            BC.say(f"  chunk {i}: {F.height:,}")
            del F, f2
            gc.collect()
        R = pl.concat(rows)
        R.write_parquet(ROWS, compression="zstd")
        o = pl.concat(outs).with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2"))
                                         .otherwise(pl.col("p1") * 1e-3))
        ref = pl.read_parquet(V11.op_dir("t03") / "pred_test_France.parquet", columns=["s1_id", "rec_id", "p"])
        j = ref.join(o.select("s1_id", "rec_id", pn="p"), on=["s1_id", "rec_id"], how="full", coalesce=True)
        r.nums.update(rows=R.height, ref_pairs=ref.height, only_ref=int(j["pn"].is_null().sum()),
                      only_new=int(j["p"].is_null().sum()), max_abs_dp=float((j["p"] - j["pn"]).abs().max()))
        r.outs.append(BC.rel(ROWS))


def score(m1, m2, rows: pl.DataFrame | None = None, recs: pl.DataFrame | None = None) -> pl.DataFrame:
    """Final France test scores (s1_id, rec_id, pp, p1, p2, p) of a stage-1 / stage-2 model pair."""
    rows = pl.read_parquet(ROWS) if rows is None else rows
    recs = france_recs() if recs is None else recs
    outs = []
    rows = rows.with_columns(q=(pl.col("s1_id") != pl.col("s1_id").shift(1)).fill_null(True).cast(pl.Int64).cum_sum())
    assert rows["q"].n_unique() == rows["s1_id"].n_unique(), "rows of a query are not contiguous"
    for cc in V.query_chunks(rows, 60_000):
        F = cc.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(cc, V.L2_FEATS)), dtype=pl.Float64))
        f2 = S2.s2_features(V.s2_input(F.filter(pl.col("p") >= V.P_FLOOR)), recs)
        f2 = f2.select("s1_id", "rec_id", p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, V.L3_FEATS))))
        outs.append(F.select("s1_id", "rec_id", "pp", "rk_pp", p1="p").join(f2, on=["s1_id", "rec_id"], how="left",
                                                                            maintain_order="left"))
    return pl.concat(outs).with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2"))
                                        .otherwise(pl.col("p1") * 1e-3))


def stage_score(name: str):
    import lightgbm as lgb
    md = V11.op_dir("t03") if name == "v11" else BC.BW / f"model_{name}"
    with BC.Run(f"test France scores with model_{name} (stage 1 + stage 2 on the cached v1.1 kept pairs)") as r:
        t0 = time.time()
        o = score(lgb.Booster(model_file=str(md / "s1_full.txt")), lgb.Booster(model_file=str(md / "s2_model.txt")))
        ref = pl.read_parquet(V11.op_dir("t03") / "pred_test_France.parquet", columns=["s1_id", "rec_id", "p"])
        j = ref.join(o.select("s1_id", "rec_id", pn="p"), on=["s1_id", "rec_id"], how="inner")
        r.nums["max_abs_dp_vs_v11"] = float((j["p"] - j["pn"]).abs().max())
        path = BC.BW / f"pred_test_France_{name}.parquet"
        o.write_parquet(path, compression="zstd")
        r.nums.update(pairs=o.height, rescored=int(o["p2"].is_not_null().sum()), sec=round(time.time() - t0, 1))
        r.outs.append(BC.rel(path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    if a.stage == "features":
        stage_features()
    elif a.stage == "score":
        stage_score(a.model)


if __name__ == "__main__":
    main()
