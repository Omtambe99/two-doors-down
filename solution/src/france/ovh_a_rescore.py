"""Rescore v1.1 France (op t03) after the France normalization layer (src/france/ovh_fr_norm.py).

The v1.1 production path of src/baseline_v11.stage_predict_test, re-run for France only with (optionally) patched
inputs, the SAME blocking union (data_cache/v1/cand_test_France.parquet = v1.1's fresh blocking, identical per
05b_results.json) and the frozen op_t03 models:
  France norm rows -> ovh layer (France-only) -> normx keys (src.blocking.add_keys: name_key, street_core, addr_text,
  block_state; indic_oov = 0 for Latin France) -> baseline_v0._prep frames -> baseline_v1.build_context over the
  full union (M5 cosines, ranks, gaps, in-degree, name-key frequencies) -> cheap equality flags + pruner_full
  (thr 0.03, cap 10; applied per query chunk = identical to baseline_v11.prune_context) -> kept pairs ->
  baseline_v1.featurize (v0 pair features + A2 KEEP_V1 on XF.prepare of the patched frames; raw names after the
  acronym fold) -> s1_full -> stage 2 (s2_model) -> p.
Nothing from src/baseline_v1.py / baseline_v11.py / src/v1/* is modified; their functions are imported.
The blocking union is kept fixed (its M2 / M6 pass scores come from the unpatched blocking): this measures the
normalization through every learned stage but not through candidate generation (FA: blocking recall is not France's
problem, R1 pseudo-pairs 99.997% in the union).

  python -m src.france.ovh_a_rescore base addr names all all_x acr
Output: data_cache/fr/ovh/a_pred_<tag>.parquet (s1_id, rec_id, p1, p2, p, pp, rk_pp + diagnostic feature columns).
"""
from __future__ import annotations

import gc
import sys
import time

from src.france.ovh_a_common import (CACHE, FR, MEM, P03, WORK, Run, patched_france, pl, rel, save_res, load_res,
                                     say)

import numpy as np  # noqa: E402

import src.baseline_v0 as B0  # noqa: E402
import src.baseline_v1 as V  # noqa: E402
import src.baseline_v11 as V11  # noqa: E402
from src import blocking as BL  # noqa: E402
from src.france import ovh_fr_norm as O  # noqa: E402
from src.v1 import features as XF  # noqa: E402
from src.v1 import pruner as PR  # noqa: E402
from src.v1 import stage2 as S2  # noqa: E402

VARIANTS = {
    "base": (),
    "addr": ("postal", "stype", "numsfx", "city"),
    "names": ("legal", "abbrev", "acr"),
    "acr": ("acr",),
    "all": O.DEFAULT_STEPS,
    "all_x": O.DEFAULT_STEPS + ("suffix", "ets"),
}
THR, CAP = V11.OPS["t03"], PR.CAP
KEEP_EXTRA = ["q_nk2_s1freq", "q_addr_s1freq", "r_addr_s1freq", "state", "city", "legal", "addr_tset", "num_extra",
              "x_name_ratio", "cos_name", "cos_addr", "bs", "rank_q", "rank_r", "q_s1freq", "r_s1freq"]


def frames(inp: dict):
    """baseline_v1.frames_test + pruner.attach_keys + XF.load_test_frames + load_recs, from (patched) France frames."""
    n1, npool, r1, rpool = inp["n1"], inp["npool"], inp["r1"], inp["rpool"]

    def keys(n):
        k = BL.add_keys(n.select("entity_id", "country", "name_latin", "addr_clean", "addr_tokens", "state_code")
                        .with_columns(name_key=pl.col("name_latin").fill_null("").str.split(" ")
                                      .list.eval(pl.element().filter(pl.element() != "")).list.unique().list.sort()
                                      .list.join(" ")))
        return k.select(nx_name=pl.col("name_latin"), nx_addr=pl.col("addr_text"), k_name_key=pl.col("name_key"),
                        k_street_core=pl.col("street_core"), k_indic_oov=pl.lit(0, pl.Int16))
    s1 = B0._prep(n1.select(B0.NORM_COLS)).with_row_index("q")
    s1 = pl.concat([s1, keys(n1)], how="horizontal")
    pool = B0._prep(npool.select(B0.NORM_COLS + ["src"])).with_row_index("r")
    pool = pl.concat([pool, keys(npool)], how="horizontal")
    xs1 = n1.select(XF.NORM_NEED).join(r1.select("entity_id", *XF.RAW_NEED), on="entity_id", how="left",
                                       maintain_order="left")
    xpool = npool.select(XF.NORM_NEED).join(rpool.select("entity_id", *XF.RAW_NEED), on="entity_id", how="left",
                                            maintain_order="left")
    recs = (npool.select(pl.col("entity_id").alias("rec_id"), "name_latin", "addr_clean", "addr_tokens",
                         "house_number", "legal_form", "addr_numbers", "src").select(S2.REC_COLS)
            .with_columns(pl.col("name_latin", "addr_clean", "addr_tokens", "house_number", "legal_form",
                                 "addr_numbers").fill_null("")))
    return s1, pool, xs1, xpool, recs


def prune_chunked(c: pl.DataFrame, s1, pool, pruner, tm: dict, rows_per_chunk: int = 3_000_000) -> pl.DataFrame:
    """= baseline_v11.prune_context (pruner prob, rank in query by prob desc / rec_id asc, keep top-1 + prob >= thr,
    cap 10), evaluated per query chunk (c is sorted by q) to bound memory."""
    codes = PR.encode(s1, pool)
    eqn = [f for f in V11.PRUNER_FEATS if f in PR.ALL_EQ]
    rid_all = pool["entity_id"]
    qv = c["q"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qv[1:] != qv[:-1]])
    bounds, lo = [], 0
    while lo < len(qv):
        idx = int(np.searchsorted(starts, lo + rows_per_chunk))
        hi = int(starts[idx]) if idx < len(starts) else len(qv)
        bounds.append((lo, hi))
        lo = hi
    outs = []
    for lo, hi in bounds:
        t0 = time.time()
        cc = c.slice(lo, hi - lo)
        qi, ri = cc["q"].to_numpy().astype(np.int64), cc["r"].to_numpy().astype(np.int64)
        eq = PR.eq_features(qi, ri, codes, eqn)
        X = PR.matrix(cc, eq, V11.PRUNER_FEATS)
        pp = PR.predict(pruner, X)
        del X, eq
        k = pl.DataFrame({"q": cc["q"], "pp": pp, "rec_id": rid_all.gather(cc["r"])})
        rk = PR.rank_in_query(k, qcol="q")
        outs.append(cc.with_columns(pp=pl.Series(pp), rk_pp=rk).filter(PR.keep_expr(THR, CAP)))
        tm["prune_s"] = tm.get("prune_s", 0) + time.time() - t0
        del cc, k, rk, pp
        gc.collect()
    return pl.concat(outs)


def score_kept(kc: pl.DataFrame, s1, pool, xs1, xpool, recs, m1, m2, tm: dict, chunk_q: int = 30_000) -> pl.DataFrame:
    """= baseline_v11.score_kept, also keeping KEEP_EXTRA feature columns for the label-free comparison."""
    outs = []
    for i, cc in enumerate(V.query_chunks(kc, chunk_q)):
        t0 = time.time()
        F = V.featurize(cc, s1, pool, xs1, xpool)
        F = F.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(F, V11.L2_FEATS)), dtype=pl.Float64))
        x = V.s2_input(F.filter(pl.col("p") >= V11.P_FLOOR))
        f2 = S2.s2_features(x, recs)
        del x
        f2 = f2.select("s1_id", "rec_id", p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, V11.L3_FEATS))))
        extra = [c for c in KEEP_EXTRA if c not in V11.DIAG]
        o = (F.select("s1_id", "rec_id", pl.col("p").alias("p1"), *V11.DIAG, *extra)
             .with_columns(pp=cc["pp"], rk_pp=cc["rk_pp"])
             .join(f2, on=["s1_id", "rec_id"], how="left", maintain_order="left")
             .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3)))
        outs.append(o)
        tm["score_s"] = tm.get("score_s", 0) + time.time() - t0
        say(f"  scored chunk {i}: {F.height:,} kept pairs ({f2.height:,} rescored) {time.time() - t0:.0f}s")
        del F, f2, o
        gc.collect()
    return pl.concat(outs)


def run(tag: str):
    steps = VARIANTS[tag]
    with Run(f"A-norm rescore '{tag}' (steps {'+'.join(steps) or 'none'}): France ovh layer -> v1.1 op t03 path "
             f"(fixed blocking union, full context, pruner_full thr {THR} cap {CAP}, s1_full, s2_model)") as r:
        tm: dict = {}
        t0 = time.time()
        inp, info = patched_france(steps)
        tm["layer_s"] = time.time() - t0
        r.nums.update({k: v for k, v in info.items() if k.startswith(("s1_changed", "pool_changed", "pool_acr",
                                                                       "type_map", "city_map"))})
        t0 = time.time()
        s1, pool, xs1, xpool, recs = frames(inp)
        del inp
        gc.collect()
        tm["frames_s"] = time.time() - t0
        pr_m, m1, m2 = V11._models("t03")
        cand = pl.read_parquet(CACHE / "v1" / f"cand_test_{FR}.parquet")
        t0 = time.time()
        cinfo: dict = {}
        c = V.build_context(cand, s1, pool, cinfo)
        del cand
        gc.collect()
        tm["context_s"] = time.time() - t0
        r.nums["bs_vs_M5_maxabs"] = cinfo.get("bs_vs_M5_maxabs")
        kc = prune_chunked(c, s1, pool, pr_m, tm)
        r.nums.update(pairs_union=c.height, pairs_kept=kc.height)
        del c
        gc.collect()
        t0 = time.time()
        xs1, xpool = XF.prepare(xs1, xpool)
        recs = recs.join(pool.select(pl.col("entity_id").alias("rec_id")).with_row_index("r")
                         .filter(pl.col("r").is_in(kc["r"].unique().implode())).select("rec_id"), on="rec_id",
                         how="semi")
        tm["entity_prep_s"] = time.time() - t0
        out = score_kept(kc, s1, pool, xs1, xpool, recs, m1, m2, tm)
        assert out["s1_id"].n_unique() == s1.height, "a France S1 has no kept candidate"
        path = WORK / f"a_pred_{tag}.parquet"
        out.write_parquet(path, compression="zstd")
        r.outs.append(rel(path))
        r.nums.update(pairs_scored=out.height, rescored_s2=int(out["p2"].is_not_null().sum()),
                      **{k: round(v, 1) for k, v in tm.items()})
        if tag == "base":   # identity check against the v1.1 France predictions
            ref = pl.read_parquet(P03 / f"pred_test_{FR}.parquet", columns=["s1_id", "rec_id", "p1", "p", "pp"])
            j = ref.join(out.select("s1_id", "rec_id", pl.col("p1").alias("p1n"), pl.col("p").alias("pn"),
                                    pl.col("pp").alias("ppn")), on=["s1_id", "rec_id"], how="full", coalesce=True)
            rep = dict(ref_pairs=ref.height, new_pairs=out.height,
                       only_ref=int(j["p1n"].is_null().sum()), only_new=int(j["p1"].is_null().sum()),
                       max_abs_dp=float((j["p"] - j["pn"]).abs().max()),
                       max_abs_dp1=float((j["p1"] - j["p1n"]).abs().max()),
                       max_abs_dpp=float((j["pp"] - j["ppn"]).abs().max()))
            r.nums.update(**{f"repro_{k}": v for k, v in rep.items()})
            save_res({"rescore_base_repro": rep})
        res = load_res().get("rescore", {})
        res[tag] = dict(steps=list(steps), layer=info, pairs_kept=kc.height, peak_rss_gb=MEM.peak, **tm)
        save_res({"rescore": res})
        del kc, s1, pool, xs1, xpool, recs, out
        gc.collect()


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)
