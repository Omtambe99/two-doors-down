"""A-adv step 1: pair-feature vectors of v1.1 (t03) for France / US / India TEST samples (recomputed through the v1.1
code path), and for US / India VAL (fold 0) and TRAIN (folds 1-4, the matcher's own training rows) samples (read from
the cached v1.1 files, whose definitions equal the production path: 05b consistency stage, p_maxabsdiff = 0).

Test path per country (identical to src/baseline_v11.stage_predict_test restricted to a query sample):
  * sample N S1 (sorted ids, seed);  R = records retrieved by them in the DEFAULT_CONFIG union
    (data_cache/v1/cand_test_<c>.parquet, the same file the v1.1 run re-created bit-identically);
  * record-side context (rank_r, bs_gap_r, r_indeg_rel) over ALL union pairs whose record is in R (= every pair that
    enters those records' group-bys), mean in-degree from the full union count; cosines from M5's TF-IDF fitted on the
    FULL pool (baseline_v1.build_context); query-side context over the sample's union rows; name-key frequencies over
    the full frames  -> exactly build_context's rows for the sampled queries;
  * pruner (pruner_full.txt): cheap flags + 34 features -> pp, rank, keep rule (thr 0.03, cap 10);
  * kept pairs: baseline_v1.featurize (72 stage-1 features) -> stage 1 -> stage-2 features (p1 >= 0.001) -> stage 2;
  * CHECK: pp, p1, p2 and the kept set must equal data_cache/v1/p/op_t03/pred_test_<c>.parquet (max |d| = 0).

Outputs (data_cache/fr/ovh/adv/): kept_<set>.parquet (ids, 72 L2 features, 48 stage-2 features, p1, p2, p, pp, rk_pp
[, y]) and union_<set>.parquet (ids, 34 pruner features, pp, rk_pp, kept [, y]) for a query sub-sample.
  python -m src.france.ovh_adv_build test France,US          # single process (peak 6.4 / 11.4 GB)
  python -m src.france.ovh_adv_build testA India             # lean 2-process path for India: context + pruner
  python -m src.france.ovh_adv_build testB India             # features + stage 1/2 + exactness check; deletes tmp
  python -m src.france.ovh_adv_build valtrain
"""
from __future__ import annotations

from src.france import ovh_adv_common as C  # noqa: I001  (sets the thread env first)

import gc  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import src.baseline_v0 as B0  # noqa: E402
import src.baseline_v1 as V  # noqa: E402
import src.baseline_v11 as H  # noqa: E402
from src import blocking as BL  # noqa: E402
from src.split import load_split  # noqa: E402
from src.v1 import features as XF  # noqa: E402
from src.v1 import pruner as PR  # noqa: E402
from src.v1 import stage2 as S2  # noqa: E402

N_Q = 50_000            # queries per sample
N_Q_UNION = 20_000      # of which: queries whose full (pre-pruning) union rows are stored for the pruner analysis
SEED = 7
THR = H.OPS[C.OP]
CAP = PR.CAP
S2F = [f for f in S2.S2_FEATURES + S2.S2_FEATURES_NUM if f != "p"]   # 47 stage-2-only features ('p' = p1)
CAND_COLS = ["methods", "s_tfidf_name_addr", "rk_tfidf_name_addr", "s_token_idf", "rk_token_idf", "s_tfidf_addr",
             "rk_tfidf_addr", "s_addr_exact"]
F32 = pl.Float32


def _qr(df: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame) -> pl.DataFrame:
    out = (df.join(s1.select(pl.col("entity_id").alias("s1_id"), pl.col("q").cast(pl.Int32)), on="s1_id", how="inner")
           .join(pool.select(pl.col("entity_id").alias("rec_id"), pl.col("r").cast(pl.Int32)), on="rec_id",
                 how="inner").drop("s1_id", "rec_id"))
    return out


def union_sub(cpath, s1, pool, samp: pl.DataFrame, info: dict) -> pl.DataFrame:
    """build_context rows (q, r, CTX, FREQ) of the sampled queries, computed from the pairs that feed them."""
    t0 = time.time()
    n_all = pl.scan_parquet(cpath).select(pl.len()).collect().item()
    sq = pl.scan_parquet(cpath).join(samp.lazy(), on="s1_id", how="semi").collect()
    n_sq = sq.height
    sq = _qr(sq, s1, pool)
    assert sq.height == n_sq, "candidate ids outside the frames"
    R = sq.select("r").unique()
    rid = pool.select(pl.col("entity_id").alias("rec_id"), pl.col("r").cast(pl.Int32)).join(R, on="r", how="semi")
    parts, step = [], 4_000_000
    for o in range(0, n_all, step):
        x = pl.scan_parquet(cpath).select("s1_id", "rec_id").slice(o, step).collect()
        x = x.join(rid, on="rec_id", how="inner").join(
            s1.select(pl.col("entity_id").alias("s1_id"), pl.col("q").cast(pl.Int32)), on="s1_id", how="inner")
        parts.append(x.select("q", "r"))
        del x
    rr = pl.concat(parts).sort("q", "r")
    del parts
    gc.collect()
    info.update(union_pairs_all=n_all, union_pairs_sample=n_sq, records_R=R.height, pairs_touching_R=rr.height)
    qi, ri = rr["q"].to_numpy().astype(np.int64), rr["r"].to_numpy().astype(np.int64)
    cos = {}
    for name, col in (("cos_name", "nx_name"), ("cos_addr", "nx_addr")):
        idx = BL.SparseIndex(analyzer="char_wb", weighting="tfidf").fit(pool[col])  # M5's vectorizer (no max_df)
        Q = idx.transform(s1[col])
        cos[name] = B0.rowdot(Q, idx.P, qi, ri)
        del idx, Q
        gc.collect()
    del qi, ri
    rr = rr.with_columns(cos_name=pl.Series(cos["cos_name"]), cos_addr=pl.Series(cos["cos_addr"]))
    del cos
    rr = rr.with_columns(bs=(0.5 * pl.col("cos_name") + 0.5 * pl.col("cos_addr")).cast(pl.Float32))
    mean_indeg = n_all / pool.height
    rr = rr.with_columns(
        rank_r=pl.col("bs").rank("min", descending=True).over("r").cast(pl.Int32),
        bs_gap_r=(pl.col("bs").max().over("r") - pl.col("bs")).cast(F32),
        r_indeg_rel=(pl.len().over("r") / mean_indeg).cast(F32))
    c = rr.join(sq, on=["q", "r"], how="inner").sort("q", "r")
    assert c.height == n_sq
    del rr, sq
    gc.collect()
    d = c.filter(pl.col("s_tfidf_name_addr").is_not_null()).select(
        (pl.col("bs") - pl.col("s_tfidf_name_addr")).abs().alias("d"))["d"]
    info["bs_vs_M5_maxabs"] = float(d.max()) if len(d) else 0.0
    c = c.with_columns(
        rank_q=pl.col("bs").rank("min", descending=True).over("q").cast(pl.Int16),
        bs_gap_q=(pl.col("bs").max().over("q") - pl.col("bs")).cast(F32),
        cn_gap_q=(pl.col("cos_name").max().over("q") - pl.col("cos_name")).cast(F32),
        ca_gap_q=(pl.col("cos_addr").max().over("q") - pl.col("cos_addr")).cast(F32),
        q_ncand=pl.len().over("q").cast(pl.Int16),
        tok_rel=(pl.col("s_token_idf") / pl.col("s_token_idf").max().over("q")).cast(F32),
        m_addr_exact=((pl.col("methods") & BL.METHOD_BITS["addr_exact"]) > 0).cast(pl.Int8),
        m_tfidf_addr=((pl.col("methods") & BL.METHOD_BITS["tfidf_addr"]) > 0).cast(pl.Int8),
        m_tfidf_name_addr=((pl.col("methods") & BL.METHOD_BITS["tfidf_name_addr"]) > 0).cast(pl.Int8),
        m_token_idf=((pl.col("methods") & BL.METHOD_BITS["token_idf"]) > 0).cast(pl.Int8),
        na_null=(pl.col("rk_tfidf_name_addr") > 10_000).fill_null(False).cast(pl.Int8),
    ).rename({"rk_tfidf_name_addr": "rk_na", "s_token_idf": "s_tok", "rk_token_idf": "rk_tok", "s_tfidf_addr": "s_ta",
              "rk_tfidf_addr": "rk_ta", "s_addr_exact": "s_ae"}).drop("s_tfidf_name_addr", "methods")
    s1f = s1.group_by("nkey").len("n_s1")
    pf = pool.group_by("nkey").len("n_pool")
    qf = (s1.select(pl.col("q").cast(pl.Int32), "nkey").join(s1f, on="nkey", how="left").join(pf, on="nkey", how="left")
          .select("q", q_s1freq=pl.col("n_s1").fill_null(0).cast(pl.Int32),
                  q_poolfreq=pl.col("n_pool").fill_null(0).cast(pl.Int32)))
    rf = (pool.select(pl.col("r").cast(pl.Int32), "nkey").join(s1f, on="nkey", how="left")
          .join(pf, on="nkey", how="left")
          .select("r", r_s1freq=pl.col("n_s1").fill_null(0).cast(pl.Int32),
                  r_poolfreq=pl.col("n_pool").fill_null(0).cast(pl.Int32)))
    c = c.join(qf, on="q", how="left", maintain_order="left").join(rf, on="r", how="left", maintain_order="left")
    info["context_s"] = round(time.time() - t0, 1)
    return c.select("q", "r", *V.CTX, *V.FREQ)


def union_hash_keep(col: str = "s1_id") -> pl.Expr:
    """deterministic ~N_Q_UNION / N_Q sub-sample of queries for the stored union rows"""
    return (pl.col(col).hash(seed=3) % N_Q) < N_Q_UNION


def stage_test(ctry: str):
    pr_m, m1, m2 = H._models(C.OP)
    with C.Run(f"build test {ctry}: {N_Q:,} sampled S1 -> v1.1 {C.OP} path (context from the pairs that feed the "
               f"sample, pruner, 72 stage-1 + stage-2 features) + exactness check vs pred_test_{ctry}") as r:
        info = {}
        s1, pool = V.frames_test(ctry)
        s1 = PR.attach_keys(s1, "test", ("s1",))
        pool = PR.attach_keys(pool, "test", ("s2", "s3"))
        samp = s1.select(pl.col("entity_id").alias("s1_id")).sort("s1_id").sample(min(N_Q, s1.height), seed=SEED)
        c = union_sub(V.V1 / f"cand_test_{ctry}.parquet", s1, pool, samp, info)
        C.say(f"{ctry} context {info}")
        # pruner, exactly baseline_v11.prune_context
        codes = PR.encode(s1, pool)
        qi, ri = c["q"].to_numpy().astype(np.int64), c["r"].to_numpy().astype(np.int64)
        eq = PR.eq_features(qi, ri, codes, [f for f in H.PRUNER_FEATS if f in PR.ALL_EQ])
        X = PR.matrix(c, eq, H.PRUNER_FEATS)
        pp = PR.predict(pr_m, X)
        rid = pool["entity_id"].gather(c["r"])
        k = pl.DataFrame({"q": c["q"], "pp": pp, "rec_id": rid})
        rk = PR.rank_in_query(k, qcol="q")
        c = c.with_columns(pp=pl.Series(pp), rk_pp=rk)
        un = pl.DataFrame({"s1_id": s1["entity_id"].gather(c["q"]), "rec_id": rid})
        un = pl.concat([un, pl.DataFrame(X, schema=H.PRUNER_FEATS)], how="horizontal").with_columns(
            pp=pl.Series(pp), rk_pp=rk, kept=c.select(PR.keep_expr(THR, CAP)).to_series())
        un.filter(union_hash_keep()).write_parquet(C.WORK / f"union_test_{ctry}.parquet", compression="zstd")
        info["union_rows_stored"] = int(un.filter(union_hash_keep()).height)
        del X, eq, k, un, codes
        gc.collect()
        kc = c.filter(PR.keep_expr(THR, CAP))
        del c
        gc.collect()
        # expensive features on the kept pairs (baseline_v11.score_kept, all columns kept)
        q_ids = s1["entity_id"].gather(kc["q"].unique().sort())
        r_ids = pool["entity_id"].gather(kc["r"].unique().sort())
        xs1, xpool = XF.prepare(*XF.load_test_frames(ctry))
        xs1 = xs1.join(q_ids.to_frame("entity_id"), on="entity_id", how="semi")
        xpool = xpool.join(r_ids.to_frame("entity_id"), on="entity_id", how="semi")
        gc.collect()
        recs = V.load_recs("test", r_ids)
        F = V.featurize(kc, s1, pool, xs1, xpool)
        F = F.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(F, V.L2_FEATS)), dtype=pl.Float64))
        f2 = S2.s2_features(V.s2_input(F.filter(pl.col("p") >= V.P_FLOOR)), recs)
        f2 = f2.with_columns(p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, V.L3_FEATS))))
        out = (F.select("s1_id", "rec_id", *V.L2_FEATS, p1="p").with_columns(pp=kc["pp"], rk_pp=kc["rk_pp"])
               .join(f2.select("s1_id", "rec_id", *S2F, "p2"), on=["s1_id", "rec_id"], how="left",
                     maintain_order="left")
               .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3)))
        del F, f2, xs1, xpool, recs, kc
        gc.collect()
        # exactness vs the production run
        ref = pl.read_parquet(H.op_dir(C.OP) / f"pred_test_{ctry}.parquet",
                              columns=["s1_id", "rec_id", "pp", "rk_pp", "p1", "p2", "p"]).join(samp, on="s1_id",
                                                                                                how="semi")
        j = out.select("s1_id", "rec_id", "pp", "p1", "p2", "p").join(ref, on=["s1_id", "rec_id"], how="full",
                                                                      coalesce=True, suffix="_ref")
        chk = dict(kept_sample=out.height, kept_ref=ref.height, only_new=int(j["p_ref"].is_null().sum()),
                   only_ref=int(j["p"].is_null().sum()))
        for col in ("pp", "p1", "p2", "p"):
            chk[f"maxabs_{col}"] = float((j[col] - j[f"{col}_ref"]).abs().max() or 0.0)
        info.update(chk)
        assert chk["only_new"] == 0 and chk["only_ref"] == 0, chk
        assert max(chk[f"maxabs_{c_}"] for c_ in ("pp", "p1", "p2", "p")) < 1e-6, chk
        path = C.WORK / f"kept_test_{ctry}.parquet"
        out.with_columns(pl.col(pl.Float64).cast(F32)).write_parquet(path, compression="zstd")
        info.update(queries=samp.height, kept_rows=out.height, rescored=int(out["p2"].is_not_null().sum()))
        r.nums.update(info)
        r.outs += [C.rel(path), C.rel(C.WORK / f"union_test_{ctry}.parquet")]
        C.res_set(["build", f"test_{ctry}"], info)
        del out, s1, pool
        gc.collect()


def stage_test_a(ctry: str):
    """Memory-lean split of stage_test (used for India, 10 GB budget), process A: context + pruner.  Writes the kept
    rows (ids + context + pp/rk_pp) to a temporary file and the union rows; process B scores them."""
    pr_m, _, _ = H._models(C.OP)
    with C.Run(f"build test {ctry} [A: context + pruner, lean 2-process path]: {N_Q:,} sampled S1") as r:
        info = {}
        s1, pool = V.frames_test(ctry)
        s1 = PR.attach_keys(s1, "test", ("s1",))
        pool = PR.attach_keys(pool, "test", ("s2", "s3"))
        samp = s1.select(pl.col("entity_id").alias("s1_id")).sort("s1_id").sample(min(N_Q, s1.height), seed=SEED)
        c = union_sub(V.V1 / f"cand_test_{ctry}.parquet", s1, pool, samp, info)
        codes = PR.encode(s1, pool)
        qi, ri = c["q"].to_numpy().astype(np.int64), c["r"].to_numpy().astype(np.int64)
        eq = PR.eq_features(qi, ri, codes, [f for f in H.PRUNER_FEATS if f in PR.ALL_EQ])
        X = PR.matrix(c, eq, H.PRUNER_FEATS)
        pp = PR.predict(pr_m, X)
        rid = pool["entity_id"].gather(c["r"])
        k = pl.DataFrame({"q": c["q"], "pp": pp, "rec_id": rid})
        rk = PR.rank_in_query(k, qcol="q")
        c = c.with_columns(pp=pl.Series(pp), rk_pp=rk)
        un = pl.DataFrame({"s1_id": s1["entity_id"].gather(c["q"]), "rec_id": rid})
        un = pl.concat([un, pl.DataFrame(X, schema=H.PRUNER_FEATS)], how="horizontal").with_columns(
            pp=pl.Series(pp), rk_pp=rk, kept=c.select(PR.keep_expr(THR, CAP)).to_series())
        un.filter(union_hash_keep()).write_parquet(C.WORK / f"union_test_{ctry}.parquet", compression="zstd")
        info["union_rows_stored"] = int(un.filter(union_hash_keep()).height)
        kc = c.filter(PR.keep_expr(THR, CAP))
        kc = pl.concat([pl.DataFrame({"s1_id": s1["entity_id"].gather(kc["q"]),
                                      "rec_id": pool["entity_id"].gather(kc["r"])}), kc], how="horizontal")
        kc.write_parquet(C.WORK / f"_tmp_kc_{ctry}.parquet")
        samp.write_parquet(C.WORK / f"_tmp_samp_{ctry}.parquet")
        info["kept_rows"] = kc.height
        r.nums.update(info)
        r.outs += [C.rel(C.WORK / f"union_test_{ctry}.parquet"), C.rel(C.WORK / f"_tmp_kc_{ctry}.parquet") + " (tmp)"]
        C.res_set(["build", f"test_{ctry}_A"], info)


def _lean_test_frames(country: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """= src.v1.features.load_test_frames (same rows and values), reading the raw columns of this country only."""
    def _one(s):
        n = pl.read_parquet(V.CACHE / f"norm_test_{s}.parquet", columns=XF.NORM_NEED).filter(
            pl.col("country") == country)
        r_ = (pl.scan_parquet(V.CACHE / f"test_{s}.parquet").select(["entity_id"] + XF.RAW_NEED)
              .join(n.select("entity_id").lazy(), on="entity_id", how="semi").collect())
        return n.join(r_, on="entity_id", how="left", maintain_order="left")
    return _one("s1"), pl.concat([_one("s2"), _one("s3")])


def stage_test_b(ctry: str):
    """Process B: expensive features, stage 1, stage 2 for the kept rows written by process A + exactness check."""
    _, m1, m2 = H._models(C.OP)
    with C.Run(f"build test {ctry} [B: 72 stage-1 + stage-2 features on the kept rows, lean path] + exactness check "
               f"vs pred_test_{ctry}") as r:
        info = {}
        kc = pl.read_parquet(C.WORK / f"_tmp_kc_{ctry}.parquet")
        samp = pl.read_parquet(C.WORK / f"_tmp_samp_{ctry}.parquet")
        s1, pool = B0.load_test_country(ctry)   # = V.frames_test without the normx strings (same q / r order)
        assert (s1["entity_id"].gather(kc["q"]) == kc["s1_id"]).all()
        assert (pool["entity_id"].gather(kc["r"]) == kc["rec_id"]).all()
        kc = kc.drop("s1_id", "rec_id")
        r_ids = pool["entity_id"].gather(kc["r"].unique().sort())
        q_ids = s1["entity_id"].gather(kc["q"].unique().sort())
        xs1, xpool = XF.prepare(*_lean_test_frames(ctry))
        xs1 = xs1.join(q_ids.to_frame("entity_id"), on="entity_id", how="semi")
        xpool = xpool.join(r_ids.to_frame("entity_id"), on="entity_id", how="semi")
        gc.collect()
        recs = V.load_recs("test", r_ids)
        F = V.featurize(kc, s1, pool, xs1, xpool)
        F = F.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(F, V.L2_FEATS)), dtype=pl.Float64))
        f2 = S2.s2_features(V.s2_input(F.filter(pl.col("p") >= V.P_FLOOR)), recs)
        f2 = f2.with_columns(p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, V.L3_FEATS))))
        out = (F.select("s1_id", "rec_id", *V.L2_FEATS, p1="p").with_columns(pp=kc["pp"], rk_pp=kc["rk_pp"])
               .join(f2.select("s1_id", "rec_id", *S2F, "p2"), on=["s1_id", "rec_id"], how="left",
                     maintain_order="left")
               .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3)))
        del F, f2, xs1, xpool, recs, kc
        gc.collect()
        ref = pl.read_parquet(H.op_dir(C.OP) / f"pred_test_{ctry}.parquet",
                              columns=["s1_id", "rec_id", "pp", "rk_pp", "p1", "p2", "p"]).join(samp, on="s1_id",
                                                                                                how="semi")
        j = out.select("s1_id", "rec_id", "pp", "p1", "p2", "p").join(ref, on=["s1_id", "rec_id"], how="full",
                                                                      coalesce=True, suffix="_ref")
        chk = dict(kept_sample=out.height, kept_ref=ref.height, only_new=int(j["p_ref"].is_null().sum()),
                   only_ref=int(j["p"].is_null().sum()))
        for col in ("pp", "p1", "p2", "p"):
            chk[f"maxabs_{col}"] = float((j[col] - j[f"{col}_ref"]).abs().max() or 0.0)
        info.update(chk)
        assert chk["only_new"] == 0 and chk["only_ref"] == 0, chk
        assert max(chk[f"maxabs_{c_}"] for c_ in ("pp", "p1", "p2", "p")) < 1e-6, chk
        path = C.WORK / f"kept_test_{ctry}.parquet"
        out.with_columns(pl.col(pl.Float64).cast(F32)).write_parquet(path, compression="zstd")
        info.update(queries=samp.height, kept_rows=out.height, rescored=int(out["p2"].is_not_null().sum()))
        r.nums.update(info)
        r.outs.append(C.rel(path))
        C.res_set(["build", f"test_{ctry}"], info)
    for f in (C.WORK / f"_tmp_kc_{ctry}.parquet", C.WORK / f"_tmp_samp_{ctry}.parquet"):
        sz = f.stat().st_size
        f.unlink()
        with open(C.LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{C.now()} | {C.now()} | 0s | cleanup: deleted own temporary file {C.rel(f)} ({sz / 1e6:.1f} MB) "
                     f"| OK | - | out: - | peak_rss -\n")


def stage_valtrain():
    """VAL (fold 0) and TRAIN (folds 1-4) samples from the cached v1.1 t03 files (per country)."""
    spl = load_split().select("s1_id", "universe", "country", "fold")
    d = H.op_dir(C.OP)
    for role in ("val", "train"):
        with C.Run(f"build {role} samples: {N_Q:,} S1 per country from the cached v1.1 {C.OP} files (kept rows + "
                   f"stage-1 {'val' if role == 'val' else 'OOF'} p + stage-2 features; union rows of a sub-sample)") as r:
            flt = (pl.col("fold") == 0) if role == "val" else (pl.col("fold") >= 1)
            # queries present in the kept rows of this role (train: v1's 400K training queries only)
            present = pl.concat([pl.scan_parquet(H.P / f"rows_{U}.parquet").filter(flt).select("s1_id").unique()
                                 .collect() for U in H.UNIVERSES])
            meta = spl.join(present, on="s1_id", how="semi")
            for ctry in ("US", "India"):
                samp = meta.filter(pl.col("country") == ctry).select("s1_id").sort("s1_id").sample(N_Q, seed=SEED)
                kept, union = [], []
                for U in H.UNIVERSES:
                    if (ctry == "India") != (U == "IN"):
                        continue
                    k = (pl.scan_parquet(H.P / f"rows_{U}.parquet").filter(flt & PR.keep_expr(THR, CAP))
                         .join(samp.lazy(), on="s1_id", how="semi")
                         .select("s1_id", "rec_id", "y", *V.L2_FEATS, "pp", "rk_pp").collect())
                    kept.append(k)
                    fp = sorted(str(f) for f in (V.FEAT / U).glob("part_*.parquet"))
                    uk = samp.filter(union_hash_keep())
                    u = (pl.scan_parquet(fp).join(uk.lazy(), on="s1_id", how="semi")
                         .select("s1_id", "rec_id", "y", *[f for f in H.PRUNER_FEATS]).collect()
                         .join(pl.read_parquet(H.P / f"pp_{U}.parquet", columns=["s1_id", "rec_id", "pp", "rk_pp"])
                               .join(uk, on="s1_id", how="semi"), on=["s1_id", "rec_id"], how="left"))
                    union.append(u)
                kept = pl.concat(kept)
                union = pl.concat(union).with_columns(kept=PR.keep_expr(THR, CAP))
                assert union["pp"].null_count() == 0
                p1src = "valpred.parquet" if role == "val" else "oof.parquet"
                s2src = "s2_val.parquet" if role == "val" else "s2_train.parquet"
                p1 = pl.read_parquet(d / p1src, columns=["s1_id", "rec_id", "p"]).join(samp, on="s1_id", how="semi")
                s2 = pl.scan_parquet(d / s2src).join(samp.lazy(), on="s1_id", how="semi").select(
                    "s1_id", "rec_id", *S2F).collect()
                if role == "val":
                    p2 = pl.read_parquet(d / "s2pred_val.parquet", columns=["s1_id", "rec_id", "p2"]).join(
                        samp, on="s1_id", how="semi")
                    s2 = s2.join(p2, on=["s1_id", "rec_id"], how="left")
                else:   # OOF p2 does not exist for training rows (stage 2 was trained on them); keep null
                    s2 = s2.with_columns(p2=pl.lit(None, F32))
                out = (kept.join(p1.rename({"p": "p1"}), on=["s1_id", "rec_id"], how="left")
                       .join(s2, on=["s1_id", "rec_id"], how="left"))
                assert out["p1"].null_count() == 0, "kept row without stage-1 p"
                if role == "val":
                    assert (out.filter(pl.col("p1") >= V.P_FLOOR)["p2"].null_count() == 0)
                    out = out.with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2"))
                                           .otherwise(pl.col("p1") * 1e-3))
                else:
                    out = out.with_columns(p=pl.col("p1"))
                path = C.WORK / f"kept_{role}_{ctry}.parquet"
                out.with_columns(pl.col(pl.Float64).cast(F32)).write_parquet(path, compression="zstd")
                upath = C.WORK / f"union_{role}_{ctry}.parquet"
                union.with_columns(pl.col(pl.Float64).cast(F32)).write_parquet(upath, compression="zstd")
                r.nums[f"{ctry}_queries"] = samp.height
                r.nums[f"{ctry}_kept_rows"] = out.height
                r.nums[f"{ctry}_union_rows"] = union.height
                r.outs += [C.rel(path), C.rel(upath)]
                C.res_set(["build", f"{role}_{ctry}"], dict(queries=samp.height, kept_rows=out.height,
                                                           union_rows=union.height,
                                                           s2_rows=int(out[S2F[0]].is_not_null().sum())))
                del kept, union, out, s2, p1
                gc.collect()


if __name__ == "__main__":
    C.MEM.start()
    what = sys.argv[1]
    if what == "test":
        for c_ in sys.argv[2].split(","):
            stage_test(c_)
    elif what == "testA":
        stage_test_a(sys.argv[2])
    elif what == "testB":
        stage_test_b(sys.argv[2])
    elif what == "valtrain":
        stage_valtrain()
    C.say(f"process peak RSS {C.MEM.peak:.1f} GB")
