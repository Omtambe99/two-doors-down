"""End-to-end reproduction of output/ (final leaderboard file, public LB 0.990913) from the organizers' raw data.

Run from anywhere (the package root is found from this file):

    python reproduce.py --data <organizers' dataset zip | student_resource folder | dataset folder>
    python reproduce.py                          # data found automatically (see src/datapath.py)
    python reproduce.py --stages usin,build      # selected stages (resumable: finished stages are skipped)
    python reproduce.py --force build            # re-run a stage even if its outputs exist
    python -m src.repro.run ...                  # the same, from the package root

Every learned object is SHIPPED in artifacts/ (see artifacts/MANIFEST.md): the transliteration maps, the pruner,
the US/India stage-1 model, the cheap filter, the stage-2 record-competition model, the France v6 stage-1/2 models,
the decision thresholds, the cross-encoder scores of the matcher's input pairs (GPU models; the xlm-roberta weights
were not kept) and the teammate's rescue-pass output files.  Everything else is recomputed here from the raw TSVs,
deterministically.

Stages (each writes under data_cache/ or work/; logs in eda_outputs/repro.log):
  prep      raw TSVs -> parquet caches, validation split (needed by the transliteration census), learned maps
            installed from artifacts/, normalisation cache, extended normalisation (normx)
  block     fresh blocking union for test US / India / France (src/v1/candidates.py, DEFAULT_CONFIG)
  usin      US/India: blocking-time context -> pruner (top-1 + pp >= 0.01, cap 10) -> 72 pair features -> cheap filter
            (86 features, no cross-encoder; top-1 + score >= theta US 0.008 / India 0.006) -> survivors = the matcher's
            input = the US/India candidate set -> cross-encoder scores of the survivors (+ gaps over the survivors) ->
            stage 1 -> stage-2 features + record competition over the survivors -> stage 2 -> two thresholds + one
            owner per record
  france    France: blocking-time context -> pruner (top-1 + pp >= 0.03, cap 10) -> pair features + sub1_sim + cexl ->
            France v6 stage 1 -> record competition over all test France pairs -> stage 2 -> thresholds 0.39/0.80 +
            one owner
  build     US/India decisions + teammate pruner-recovery band (src/stack_recovery_band.py) + teammate blocking-miss
            pairs (src/stack_bm.py) + France v6 rows -> output_repro/{matching_results.tsv, candidate_pairs.tsv}
  verify    sha256 of both files vs the leaderboard file + the official validator (--check-ids)
"""
from __future__ import annotations

import os

THREADS = os.environ.get("REPRO_THREADS", "16")
for _v in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "BLOCKING_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "V1_THREADS", "V1B_THREADS", "V11_THREADS", "S2_THREADS", "BV0_THREADS", "RC_THREADS", "OVH_THREADS",
           "T01_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = THREADS
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

K = ["s1_id", "rec_id"]
ART = ROOT / "artifacts"
CACHE = ROOT / "data_cache"
WORK = ROOT / "work"
OUT = ROOT / "output_repro"
LOGF = ROOT / "eda_outputs" / "repro.log"
PREP = ROOT / "src" / "prep"
CFG = json.loads((ART / "config.json").read_text(encoding="utf-8"))
HEAD_M = "source1_entity_id\tmatched_entity_ids"
HEAD_C = "source1_entity_id\tcandidate_entity_ids"


# ---------------------------------------------------------------------------------------------------------------------
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    LOGF.parent.mkdir(parents=True, exist_ok=True)
    line = f"{now()} | {msg}"
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def art(rel: str) -> Path:
    p = ART / rel
    assert p.exists(), f"missing artifact {p}"
    return p


def read_lines(p: Path) -> list[str]:
    with open(p, "r", encoding="utf-8", newline="") as f:
        d = f.read()
    assert "\r" not in d and d.endswith("\n"), p
    return d[:-1].split("\n")


def write_lines(p: Path, lines: list[str]):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def pairs_of(lines: list[str]) -> pl.DataFrame:
    s, r = [], []
    for ln in lines:
        sid, _, ids = ln.partition("\t")
        if ids:
            for x in ids.split(","):
                s.append(sid)
                r.append(x)
    return pl.DataFrame({"s1_id": s, "rec_id": r}, schema={"s1_id": pl.Utf8, "rec_id": pl.Utf8})


def test_s1() -> pl.DataFrame:
    return pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "country", "row_idx"]).sort("row_idx")


def rows_by_s1(pairs: pl.DataFrame) -> dict[str, str]:
    g = pairs.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
    return dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list()))


class Stage:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        log(f"START {self.name}")
        return self

    def __exit__(self, et, ev, tb):
        st = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        log(f"END   {self.name} | {st} | {time.time() - self.t0:.0f}s")
        return False


def run_py(args: list[str], name: str):
    """Run a python step from ROOT; stdout/stderr -> eda_outputs/repro_<name>.out"""
    outp = ROOT / "eda_outputs" / f"repro_{name}.out"
    outp.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT))
    with open(outp, "w", encoding="utf-8") as fo:
        p = subprocess.run([sys.executable, "-u", *args], cwd=str(ROOT), env=env, stdout=fo, stderr=subprocess.STDOUT)
    assert p.returncode == 0, f"{name} failed (exit {p.returncode}); see {outp}"


# =====================================================================================================================
# prep
# =====================================================================================================================
def stage_prep():
    with Stage("prep: caches, split, learned maps, normalisation, normx"):
        for d in (CACHE, CACHE / "v1", WORK, ROOT / "eda_outputs"):
            d.mkdir(parents=True, exist_ok=True)
        run_py([str(PREP / "03_build_cache.py")], "prep_cache")
        run_py([str(PREP / "03_make_split.py")], "prep_split")
        # learned transliteration maps: SHIPPED (re-learning them from the training data flips one tied token)
        for f in ("03b_indic_token_dict.parquet", "03b_latin_canon.parquet", "03b_state_map.parquet",
                  "03b_legal_map.parquet"):
            shutil.copyfile(art(f"learned_maps/{f}"), ROOT / "eda_outputs" / f)
        run_py([str(PREP / "03n_build_norm_cache.py"), "--no-coverage"], "prep_norm")
        run_py(["-m", "src.v1.candidates", "normx"], "prep_normx")


# =====================================================================================================================
# block
# =====================================================================================================================
def stage_block():
    for c in ("US", "India", "France"):
        with Stage(f"block: fresh blocking union, test {c}"):
            run_py(["-m", "src.v1.candidates", "test", c], f"block_{c}")
            st = json.loads((ROOT / "eda_outputs" / f"04a_stats_test_{c}.json").read_text(encoding="utf-8"))
            log(f"block {c}: {st['profile']['pairs']:,} pairs; tie ranks (reference order of equal top-25 scores): "
                f"{st.get('tie_ranks')}")


# =====================================================================================================================
# US / India
# =====================================================================================================================
CE_FEATS = ["ce", "ce_gap_q", "cexl", "cexl_gap_q"]


def usin_ce(ctry: str) -> pl.DataFrame:
    """Cross-encoder scores (shipped) of the filter survivors = the matcher's input: ce (MiniLM ce2 full model) and cexl
    (xlm-roberta-large, mean of the two cross-fitted models)."""
    return pl.read_parquet(art(f"ce_scores/usin_test_ce_{ctry}.parquet"), columns=[*K, "ce", "cexl"])


def usin_rows(ctry: str):
    """= src/cf/testdump.dump without the cross-encoder: context -> pruner -> keep (top-1 + pp >= 0.01, cap 10) -> the
    72 pair features (the cheap filter's inputs; no cross-encoder, no stage-1 score)."""
    import lightgbm as lgb
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    PR, XF = V11.PR, V11.XF
    out = WORK / f"test_rows_{ctry}.parquet"
    pr_m = lgb.Booster(model_file=str(art("models/pruner_full.txt")))
    L2b = [f for f in lgb.Booster(model_file=str(art("models/usin_stage1_full.txt"))).feature_name()
           if f not in CE_FEATS]
    tm: dict = {}
    cand = pl.read_parquet(V.V1 / f"cand_test_{ctry}.parquet")
    s1, pool = V.frames_test(ctry)
    s1 = PR.attach_keys(s1, "test", ("s1",))
    pool = PR.attach_keys(pool, "test", ("s2", "s3"))
    c = V.build_context(cand, s1, pool)
    del cand
    gc.collect()
    kc = V11.prune_context(c, s1, pool, pr_m, CFG["usin_pruner_thr"], tm)
    del c
    gc.collect()
    xs1, xpool = XF.prepare(*XF.load_test_frames(ctry))
    outs = []
    for cc in V.query_chunks(kc, 60_000):
        F = V.featurize(cc, s1, pool, xs1, xpool)
        outs.append(F.select(*K, *L2b).with_columns(pp=cc["pp"], rk_pp=cc["rk_pp"]))
        del F
        gc.collect()
    df = pl.concat(outs)
    df.write_parquet(out)
    log(f"usin rows {ctry}: {df.height:,} kept pairs, {df['s1_id'].n_unique():,} S1")


GAPS = ["bs", "cos_name", "x_name_tset", "addr_jacc", "addr_tset", "x_name_ratio", "m_tfidf_name_addr"]


def add_ctx(df: pl.DataFrame) -> pl.DataFrame:
    """= src/cf/filt.add_ctx (query-level context over the kept set)."""
    q = pl.col("s1_id")
    return df.with_columns(
        f_nkept=pl.len().over(q).cast(pl.Float32),
        f_pp_max=pl.col("pp").max().over(q).cast(pl.Float32),
        f_pp_gap=(pl.col("pp").max().over(q) - pl.col("pp")).cast(pl.Float32),
        f_pp_ratio=(pl.col("pp") / pl.col("pp").max().over(q)).cast(pl.Float32),
        f_pp_sum=pl.col("pp").sum().over(q).cast(pl.Float32),
        **{f"f_gap_{c}": (pl.col(c).max().over(q) - pl.col(c)).cast(pl.Float32) for c in GAPS})


def survivors(fs: pl.DataFrame, theta: dict) -> pl.DataFrame:
    """= src/cf/frontier.survivors: top-1 by filter score + filter score >= theta[country]."""
    x = fs.sort(["s1_id", "fs", "rec_id"], descending=[False, True, False]).with_columns(
        _rk=pl.int_range(pl.len()).over("s1_id"))
    th = pl.lit(None, pl.Float64)
    for c, t in theta.items():
        th = pl.when(pl.col("country") == c).then(pl.lit(float(t))).otherwise(th)
    return x.filter((pl.col("_rk") == 0) | (pl.col("fs") >= th)).drop("_rk")


def usin_filter(ctry: str):
    """= src/cf/filt.stage_test + survivors."""
    import lightgbm as lgb
    import src.baseline_v1 as V
    m = lgb.Booster(model_file=str(art("models/usin_filter_full.txt")))
    fs_feats = m.feature_name()
    base = [f for f in fs_feats if f in pl.read_parquet_schema(WORK / f"test_rows_{ctry}.parquet")]
    te = add_ctx(pl.read_parquet(WORK / f"test_rows_{ctry}.parquet", columns=[*K] + base))
    pt = m.predict(V.to_matrix(te, fs_feats), num_threads=int(THREADS))
    fs = te.select(*K, "pp").with_columns(fs=pl.Series(pt))
    fs.write_parquet(WORK / f"fs_test_{ctry}.parquet")
    sv = survivors(fs.with_columns(country=pl.lit(ctry)), CFG["filter_theta"])
    sv.select(K).write_parquet(WORK / f"surv_test_{ctry}.parquet")
    log(f"usin filter {ctry}: kept {fs.height:,} -> survivors {sv.height:,} "
        f"({fs.height / fs['s1_id'].n_unique():.3f} -> {sv.height / fs['s1_id'].n_unique():.3f} per S1)")


def usin_match(ctry: str):
    """= src/cf/matcher stages p1 (test part), s2 (test), rc (test), test: the matcher on the filter survivors only.
    Cross-encoder scores of the survivors + their gaps to the query's best SURVIVOR -> stage 1 -> stage-2 features +
    record competition over the survivor pool -> stage 2."""
    import lightgbm as lgb
    import src.baseline_v1 as V
    from src.v1 import rc_features as RCF
    from src.v1 import stage2 as S2
    m1 = lgb.Booster(model_file=str(art("models/usin_stage1_full.txt")))
    L2 = m1.feature_name()
    sv = pl.read_parquet(WORK / f"surv_test_{ctry}.parquet")
    ce = usin_ce(ctry)
    assert ce.height == sv.height and ce.join(sv, on=K, how="semi").height == sv.height, \
        "cross-encoder scores must cover exactly the survivors"
    ce = ce.with_columns(ce_gap_q=(pl.col("ce").max().over("s1_id") - pl.col("ce")).cast(pl.Float32),
                         cexl_gap_q=(pl.col("cexl").max().over("s1_id") - pl.col("cexl")).cast(pl.Float32))
    tr = (pl.read_parquet(WORK / f"test_rows_{ctry}.parquet").join(sv, on=K, how="semi")
          .join(ce, on=K, how="left", maintain_order="left"))
    assert tr.height == sv.height and tr["ce"].null_count() == 0 and tr["cexl"].null_count() == 0
    tr = tr.with_columns(p1=pl.Series(V.predict_np(m1, V.to_matrix(tr, L2)), dtype=pl.Float64))
    tr.write_parquet(WORK / f"test_rows_surv_{ctry}.parquet")
    log(f"usin p1 {ctry}: stage 1 on {tr.height:,} survivors (cross-encoder scores + gaps over the survivors)")
    # stage-2 base features on survivors with p1 >= 0.001
    t2 = tr.filter(pl.col("p1") >= V.P_FLOOR).select(*K, pl.lit(ctry).alias("universe"), pl.lit(ctry).alias("country"),
                                                    *L2, p=pl.col("p1"))
    recs = V.load_recs("test", t2["rec_id"])
    f = S2.s2_features(V.s2_input(t2), recs)
    del t2, recs
    gc.collect()
    # record competition: claimant pool = all test survivors of the country
    t = tr.select(*K, universe=pl.lit(ctry), p=pl.col("p1"))
    rc = RCF.rc_features(t, t)
    assert rc.height == t.height and rc["rc_max_oth"].null_count() == 0
    m2 = lgb.Booster(model_file=str(art("models/usin_stage2_rc_s0.txt")))
    feats = json.loads(art("models/usin_stage2_base_features.json").read_text()) + RCF.RC_FEATS
    assert m2.feature_name() == feats
    f = f.join(rc, on=K, how="left", maintain_order="left")
    assert f["rc_max_oth"].null_count() == 0
    p2 = V.predict_np(m2, V.to_matrix(f, feats))
    s = (tr.select(*K, "p1").join(f.select(K).with_columns(p2=pl.Series(p2, dtype=pl.Float64)), on=K, how="left")
         .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3)))
    assert s.height == tr.height
    s.write_parquet(WORK / f"scores_test_{ctry}.parquet")
    log(f"usin scores {ctry}: {s.height:,} survivor pairs, {int(s['p2'].is_not_null().sum()):,} rescored by stage 2")


def decide(scores: pl.DataFrame, taus) -> pl.DataFrame:
    """two thresholds (top-1 >= tau1, others >= tau2; ties rec_id asc) + one owner per record."""
    import src.france.make_variant as MV
    sc = scores.select(*K, score="p")
    return MV.one_owner(MV.two_tau(sc, *taus), sc)


def stage_usin():
    for c in ("US", "India"):
        with Stage(f"usin {c}: rows -> filter -> matcher -> decisions"):
            usin_rows(c)
            gc.collect()
            usin_filter(c)
            usin_match(c)
            pred = decide(pl.read_parquet(WORK / f"scores_test_{c}.parquet"), tuple(CFG["usin_taus"][c]))
            pred.write_parquet(WORK / f"pred_{c}.parquet")
            log(f"usin decisions {c}: {pred.height:,} predicted pairs")
            gc.collect()


# =====================================================================================================================
# France
# =====================================================================================================================
def stage_france():
    with Stage("france: rows -> v6 stage 1 -> record competition -> stage 2 -> decisions"):
        import lightgbm as lgb
        import src.baseline_v1 as V
        import src.baseline_v11 as V11
        from src.france import ovh_a_common as AC
        from src.france import ovh_a_rescore as AR
        from src.france import ovh_b_test as BTst
        from src.france import v2_feat as VF
        from src.france import v4_common as C4
        from src.v1 import features as XF
        from src.v1 import rc_features as RCF
        from src.v1 import stage2 as S2
        # test France kept rows = src/france/ovh_b_test.stage_features (v1.1 production path for France)
        tm: dict = {}
        inp, _ = AC.patched_france(())
        s1, pool, xs1, xpool, recs = AR.frames(inp)
        del inp
        pr_m = lgb.Booster(model_file=str(art("models/pruner_full.txt")))
        cand = pl.read_parquet(V.V1 / "cand_test_France.parquet")
        c = V.build_context(cand, s1, pool, {})
        del cand
        gc.collect()
        kc = AR.prune_chunked(c, s1, pool, pr_m, tm)
        del c
        gc.collect()
        xs1, xpool = XF.prepare(xs1, xpool)
        rows = []
        for cc in V.query_chunks(kc, 30_000):
            F = V.featurize(cc, s1, pool, xs1, xpool).with_columns(pp=cc["pp"], rk_pp=cc["rk_pp"])
            rows.append(F.select("s1_id", "rec_id", "pp", "rk_pp", *BTst.COLS))
            del F
            gc.collect()
        R = pl.concat(rows)
        R.write_parquet(WORK / "test_France_rows.parquet", compression="zstd")
        log(f"france rows: {R.height:,} kept pairs, {R['s1_id'].n_unique():,} S1")
        del rows, s1, pool, xs1, xpool
        gc.collect()
        # France v6: stage-1 inputs = rows + sub1_sim + cexl / cexl_gap_q (shipped test France cexl)
        x = VF.attach(R, "test")
        x = C4.attach_cx(x, pl.read_parquet(art("ce_scores/france_test_cexl.parquet")))
        m1 = lgb.Booster(model_file=str(art("models/france_v6_stage1_full.txt")))
        L2 = m1.feature_name()
        m2 = lgb.Booster(model_file=str(art("models/france_v6_stage2.txt")))
        L3 = m2.feature_name()
        pfull = V.predict_np(m1, V.to_matrix(x, L2))
        tp = x.select(*K).with_columns(universe=pl.lit("FR_test"), p=pl.Series(pfull, dtype=pl.Float64))
        rc = RCF.rc_features(tp, tp)
        assert rc.height == tp.height and rc["rc_max_oth"].null_count() == 0
        frecs = BTst.france_recs()
        outs = []
        for cc in V2T_query_chunks(x, 60_000):
            cc = cc.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(cc, L2)), dtype=pl.Float64))
            f2 = S2.s2_features(V.s2_input(cc.filter(pl.col("p") >= V.P_FLOOR)), frecs)
            f2 = f2.join(rc.select(*K, *RCF.RC_FEATS), on=K, how="left", maintain_order="left")
            assert f2["rc_max_oth"].null_count() == 0
            f2 = f2.select(*K, p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, L3))))
            outs.append(cc.select(*K, p1="p").join(f2, on=K, how="left", maintain_order="left"))
        sc = pl.concat(outs).with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2"))
                                          .otherwise(pl.col("p1") * 1e-3))
        sc.write_parquet(WORK / "scores_test_France.parquet")
        pred = decide(sc, tuple(CFG["france_taus"]))
        pred.write_parquet(WORK / "pred_France.parquet")
        log(f"france: {sc.height:,} scored pairs, {int(sc['p2'].is_not_null().sum()):,} by stage 2, "
            f"{pred.height:,} predicted")


def V2T_query_chunks(rows: pl.DataFrame, n: int):
    """= src/france/v2_train._query_chunks (contiguous query chunks of ~n rows)."""
    from src.france import v2_train as V2T
    return V2T._query_chunks(rows, n)


# =====================================================================================================================
# build
# =====================================================================================================================
def stage_build():
    with Stage("build: t01 base -> recovery band -> blocking-miss pairs -> final assembly"):
        import src.v1.pruner as PR
        shutil.rmtree(WORK / "build", ignore_errors=True)   # the stacking scripts never overwrite their outputs
        s1 = test_s1()
        ids = s1["entity_id"].to_list()
        ctry_of = dict(zip(ids, s1["country"].to_list()))
        T = ART / "teammate"
        f29 = T / "29_REC_FRV5"
        m29 = read_lines(f29 / "matching_results.tsv")
        c29 = read_lines(f29 / "candidate_pairs.tsv")
        # kept sets: US/India t01 (pp >= 0.01), and the v1.1 kept set (pp >= 0.03) = output_v11 candidates
        kept = {c: pl.read_parquet(WORK / f"test_rows_{c}.parquet", columns=[*K, "pp", "rk_pp"]) for c in ("US", "India")}
        frr = pl.read_parquet(WORK / "test_France_rows.parquet", columns=K)
        t01_keys = pl.concat([kept[c].select(K) for c in ("US", "India")])
        v11_keys = pl.concat([kept[c].filter(PR.keep_expr(CFG["v11_pruner_thr"], 10)).select(K) for c in ("US", "India")]
                             + [frr])
        v11_map, t01_map = rows_by_s1(v11_keys), rows_by_s1(t01_keys)
        v11_lines = [HEAD_C] + [f"{s}\t{v11_map.get(s, '')}" for s in ids]
        write_lines(WORK / "output_v11" / "candidate_pairs.tsv", v11_lines)
        # the v1.1 candidate rows of France must equal the France rows of the teammate's candidate file (sanity)
        fr_eq = all(a == b for a, b, s in zip(v11_lines[1:], c29[1:], ids) if ctry_of[s] == "France")
        assert fr_eq, "France kept set differs from the France rows of 29's candidate file"
        # t01 base: US/India rows = our decisions, France rows = 29's (France v5; replaced in the final assembly)
        pred = pl.concat([pl.read_parquet(WORK / f"pred_{c}.parquet") for c in ("US", "India")])
        pmap = rows_by_s1(pred)
        b = WORK / "build"
        m_t01 = [HEAD_M] + [(f"{s}\t{pmap.get(s, '')}" if ctry_of[s] != "France" else m29[i + 1])
                            for i, s in enumerate(ids)]
        c_t01 = [HEAD_C] + [(f"{s}\t{t01_map.get(s, '')}" if ctry_of[s] != "France" else v11_lines[i + 1])
                            for i, s in enumerate(ids)]
        write_lines(b / "t01" / "matching_results.tsv", m_t01)
        write_lines(b / "t01" / "candidate_pairs.tsv", c_t01)
        # teammate pruner-recovery band, then teammate blocking-miss pairs (unchanged scripts)
        rel = lambda p: str(p.relative_to(ROOT)).replace("\\", "/")  # noqa: E731
        run_py(["-m", "src.stack_recovery_band", "--t01-dir", rel(b / "t01"), "--rec-dir", rel(f29), "--base24",
                rel(T / "24_FCX_RC_FRV4" / "matching_results.tsv"), "--cand-v11",
                rel(WORK / "output_v11" / "candidate_pairs.tsv"), "--out-dir", rel(b / "rec"), "--no-validate"],
               "build_rec")
        run_py(["src/stack_bm.py", "--base-dir", str(b / "rec"), "--bm-new", str(T / "36_BM_REC_FRV5"), "--bm-base",
                str(f29), "--out-dir", str(b / "bm"), "--union-dir", str(CACHE / "v1"), "--france-eq", str(f29),
                "--no-validator"], "build_bm")
        # final assembly (= src/cf/cf2.final41, then France rows of France v6)
        m_bm, c_bm = read_lines(b / "bm" / "matching_results.tsv"), read_lines(b / "bm" / "candidate_pairs.tsv")
        surv = pl.concat([pl.read_parquet(WORK / f"surv_test_{c}.parquet") for c in ("US", "India")])
        d = t01_keys.join(surv, on=K, how="anti")
        drop = set(zip(d["s1_id"].to_list(), d["rec_id"].to_list()))
        rec_inf = pairs_of(c29[1:]).join(pairs_of(v11_lines[1:]), on=K, how="anti")
        rec_inf = rec_inf.filter(pl.col("s1_id").replace_strict(ctry_of, default="?") != "France")
        rec_map: dict[str, set] = {}
        for s_, r_ in rec_inf.iter_rows():
            rec_map.setdefault(s_, set()).add(r_)
        frp = rows_by_s1(pl.read_parquet(WORK / "pred_France.parquet"))
        mlines, clines = [HEAD_M], [HEAD_C]
        for i, sid in enumerate(ids):
            if ctry_of[sid] == "France":
                mlines.append(f"{sid}\t{frp.get(sid, '')}")
                clines.append(v11_lines[i + 1])
                continue
            mlines.append(m_bm[i + 1])
            ids_ = c_bm[i + 1].partition("\t")[2]
            rid = ids_.split(",") if ids_ else []
            keep = [r for r in rid if (sid, r) not in drop]
            if sid in rec_map:
                ks = set(keep)
                keep = keep + sorted(r for r in rec_map[sid] if r not in ks)
            clines.append(f"{sid}\t{','.join(keep)}")
        write_lines(OUT / "matching_results.tsv", mlines)
        write_lines(OUT / "candidate_pairs.tsv", clines)
        log(f"build: wrote {OUT / 'matching_results.tsv'} and {OUT / 'candidate_pairs.tsv'}")
        provenance(s1, mlines, clines, surv, rec_inf, frr)


def provenance(s1: pl.DataFrame, mlines: list[str], clines: list[str], surv: pl.DataFrame, rec_inf: pl.DataFrame,
               frr: pl.DataFrame):
    """Where the pairs of the output come from (log + work/provenance.json; the output files are not touched):
    matched = our decisions (pred_<C>) + pairs added by the teammate's passes (recovery band / blocking-miss) - our
    decisions displaced by them (one owner per record); candidates = survivors (France: kept set) + recovery + BM."""
    s = s1.select(s1_id="entity_id", country="country")
    m, c = pairs_of(mlines[1:]).join(s, on="s1_id"), pairs_of(clines[1:]).join(s, on="s1_id")
    pred = pl.concat([pl.read_parquet(WORK / f"pred_{x}.parquet").select(K) for x in ("US", "India", "France")])
    out = {}
    for ctry in ("US", "India", "France"):
        mm, cc = m.filter(pl.col("country") == ctry), c.filter(pl.col("country") == ctry)
        added = mm.join(pred, on=K, how="anti")
        a_rec = added.join(rec_inf, on=K, how="semi").height
        pc = pred.join(s, on="s1_id").filter(pl.col("country") == ctry)
        base = surv if ctry != "France" else frr
        rest = cc.join(base, on=K, how="anti")
        c_rec = rest.join(rec_inf, on=K, how="semi").height
        n1 = s.filter(pl.col("country") == ctry).height
        out[ctry] = dict(s1=n1, matched=mm.height, ours=mm.height - added.height, teammate_recovery_band=a_rec,
                         teammate_blocking_miss=added.height - a_rec, ours_displaced=pc.join(mm, on=K, how="anti").height,
                         candidates=cc.height, cand_per_s1=round(cc.height / n1, 4),
                         cand_matcher_input=cc.height - rest.height, cand_recovery=c_rec,
                         cand_blocking_miss=rest.height - c_rec)
        o = out[ctry]
        log(f"provenance {ctry}: matched {o['matched']:,} = ours {o['ours']:,} + teammate recovery band "
            f"{o['teammate_recovery_band']:,} + teammate blocking-miss {o['teammate_blocking_miss']:,} (ours displaced "
            f"{o['ours_displaced']:,}) | candidates {o['candidates']:,} ({o['cand_per_s1']}/S1) = "
            f"{'survivors' if ctry != 'France' else 'kept set'} {o['cand_matcher_input']:,} + recovery "
            f"{o['cand_recovery']:,} + blocking-miss {o['cand_blocking_miss']:,}")
    (WORK / "provenance.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# =====================================================================================================================
# verify
# =====================================================================================================================
def stage_verify():
    with Stage("verify: sha256 vs the leaderboard file + official validator"):
        exp = CFG["expected_sha256"]
        got = {"matching_results.tsv": sha256(OUT / "matching_results.tsv"),
               "candidate_pairs.tsv": sha256(OUT / "candidate_pairs.tsv")}
        for k, v in got.items():
            log(f"verify: {k} sha256 {v} {'== expected' if v == exp[k] else '!= EXPECTED ' + exp[k]}")
        from src import datapath
        val = datapath.validator()
        if val is None:
            val_ok = True
            log("verify: official validator NOT FOUND (no utils/validate_submission.py next to the dataset): skipped; "
                "the sha256 check above is the reproduction test")
        else:
            p = subprocess.run([sys.executable, str(val), "--matching", "matching_results.tsv", "--candidate",
                                "candidate_pairs.tsv", "--test-dir", str(datapath.test_dir()), "--check-ids"],
                               cwd=str(OUT), capture_output=True, text=True, encoding="utf-8", errors="replace")
            (OUT / "validator.out").write_text(p.stdout + p.stderr, encoding="utf-8")
            val_ok = p.returncode == 0
            log(f"verify: official validator exit {p.returncode} ({'PASS' if val_ok else 'FAIL'})")
        ok = all(got[k] == exp[k] for k in got) and val_ok
        log(f"verify: REPRODUCTION {'OK: output_repro/ is byte-identical to output/' if ok else 'MISMATCH'}")
        assert ok


STAGES = {"prep": stage_prep, "block": stage_block, "usin": stage_usin, "france": stage_france, "build": stage_build,
          "verify": stage_verify}
DONE = {"prep": lambda: (CACHE / "v1" / "normx_test_s3.parquet").exists(),
        "block": lambda: all((CACHE / "v1" / f"cand_test_{c}.parquet").exists() for c in ("US", "India", "France")),
        "usin": lambda: all((WORK / f"pred_{c}.parquet").exists() for c in ("US", "India")),
        "france": lambda: (WORK / "pred_France.parquet").exists(),
        "build": lambda: (OUT / "candidate_pairs.tsv").exists(),
        "verify": lambda: False}


def use_data(arg):
    """--data: a zip (unpacked once into <root>/data_raw/ with the standard library) or a folder; exported as BER_DATA
    so every stage and every subprocess resolves the same data (src/datapath.py)."""
    if not arg:
        return
    from src.datapath import launch_dir
    p = (launch_dir() / Path(arg).expanduser()).resolve()
    if not p.exists():
        raise SystemExit(f"--data {p} does not exist")
    if p.is_file() and p.suffix.lower() == ".zip":
        import zipfile
        dst = ROOT / "data_raw"
        mark = dst / ".unpacked_from"
        tag = f"{p.name} {p.stat().st_size}"
        if not (mark.exists() and mark.read_text(encoding="utf-8") == tag):
            log(f"data: unpacking {p} -> {dst}")
            shutil.rmtree(dst, ignore_errors=True)
            with zipfile.ZipFile(p) as z:
                z.extractall(dst)
            mark.write_text(tag, encoding="utf-8")
        p = dst
    os.environ["BER_DATA"] = str(p)


def preflight(stages, data_arg=None):
    """Fail fast on what would break or silently change the result; warn on what is only unproven."""
    import platform
    from importlib import metadata

    from src import datapath
    log(f"preflight: python {platform.python_version()} ({platform.system()} {platform.machine()}), "
        f"{os.cpu_count()} CPUs, threads {THREADS}")
    if sys.version_info[:2] not in ((3, 11), (3, 12), (3, 13)):
        log("preflight: WARNING python 3.11-3.13 expected (proven on 3.13.13)")
    if platform.machine().lower() not in ("x86_64", "amd64"):
        log(f"preflight: WARNING {platform.machine()}: only x86-64 is supported (proven)")
    for mod in ("pyarrow", "lightgbm", "sparse_dot_topn", "rapidfuzz", "scipy.sparse", "sklearn", "psutil",
                "indic_transliteration"):
        try:
            __import__(mod)
        except (ImportError, OSError) as e:
            hint = ("  On Debian/Ubuntu: sudo apt-get install -y libgomp1 (RHEL: dnf install libgomp)"
                    if "libgomp" in str(e) else "")
            raise SystemExit(f"preflight: cannot import {mod}: {e}.  pip install -r requirements-repro.txt.{hint}")
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as cpu
        if not (cpu.get("AVX2") and cpu.get("FMA3")):
            raise SystemExit("preflight: this CPU/VM does not expose AVX2+FMA3; numpy's float32 log then takes a scalar "
                             "path with different last bits and the blocking scores change.  Use a machine with AVX2.")
    except ImportError:
        log("preflight: WARNING cannot read numpy CPU features")
    pins = {}
    req = ROOT / "requirements-repro.txt"
    if req.exists():
        for ln in req.read_text(encoding="utf-8").splitlines():
            ln = ln.split("#")[0].split(";")[0].strip()
            if "==" in ln:
                n, v = ln.split("==", 1)
                pins[n.strip()] = v.strip()
    diff = []
    for n, v in pins.items():
        try:
            have = metadata.version(n)
        except metadata.PackageNotFoundError:
            raise SystemExit(f"preflight: {n} is not installed: pip install -r requirements-repro.txt")
        if have != v:
            diff.append(f"{n} {have} (pinned {v})")
    log("preflight: package versions " + ("= requirements-repro.txt" if not diff else
        "DIFFER from the pins (byte-identity is proven only with the pins): " + ", ".join(diff)))
    try:
        import psutil
        ram = psutil.virtual_memory().total / 2 ** 30
        disk = shutil.disk_usage(ROOT).free / 2 ** 30
        log(f"preflight: RAM {ram:.0f} GB, free disk {disk:.0f} GB")
        if ram < 24:
            log("preflight: WARNING less than 24 GB RAM (peak use about 13 GB)")
        if disk < 12:
            log("preflight: WARNING less than 12 GB free disk (the run writes about 9 GB)")
    except Exception:
        pass
    use_data(data_arg)
    need_raw = "prep" in stages and not DONE["prep"]()
    sr = datapath.student_resource(required=need_raw)
    if not datapath._is_sr(sr):
        log("preflight: data not found (not needed: prep already done); verify will use the sha256 check only")
    else:
        log(f"preflight: data {sr} (validator "
            f"{'found' if datapath.validator() else 'not found: verify will use the sha256 check only'})")


def acquire_lock():
    """One reproduction run per folder: a second run started while the first is alive would overwrite and delete the
    first run's intermediate files (e.g. the blocking chunk folders).  A lock left by a crashed run is taken over."""
    import atexit

    import psutil
    lock = WORK / ".repro.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text(encoding="utf-8").split()[0])
        except (ValueError, IndexError, OSError):
            pid = -1
        alive = False
        if pid > 0 and pid != os.getpid() and psutil.pid_exists(pid):
            try:
                alive = "python" in psutil.Process(pid).name().lower()
            except psutil.Error:
                alive = False
        if alive:
            raise SystemExit(f"another reproduction run (pid {pid}) is still running in {ROOT}.  Wait for it to finish "
                             f"(eda_outputs/repro.log) or stop it; if it is not running, delete {lock}.")
        log(f"lock: taking over a stale lock (pid {pid} is not running)")
    lock.write_text(f"{os.getpid()} {now()}", encoding="utf-8")

    def _release():
        try:
            if lock.read_text(encoding="utf-8").split()[0] == str(os.getpid()):
                lock.unlink()
        except OSError:
            pass
    atexit.register(_release)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Regenerate output/ (matching_results.tsv, candidate_pairs.tsv) "
                                             "byte-identically from the organizers' data")
    ap.add_argument("--data", default=None, help="the organizers' dataset: zip file, student_resource folder or "
                                                 "dataset folder (default: found automatically)")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--force", default="", help="comma-separated stages to re-run even if done")
    a = ap.parse_args(argv)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    force = set(s.strip() for s in a.force.split(",") if s.strip())
    bad = (set(stages) | force) - set(STAGES)
    if bad:
        ap.error(f"unknown stage(s) {sorted(bad)}; choose from {list(STAGES)}")
    for d in (CACHE, CACHE / "v1", WORK, OUT, ROOT / "eda_outputs"):
        d.mkdir(parents=True, exist_ok=True)
    acquire_lock()
    log("=" * 40 + " new run " + "=" * 40)
    log(f"repro run: stages {','.join(stages)} (threads {THREADS}, root {ROOT})")
    preflight(stages, a.data)
    for st in stages:
        if st not in force and DONE[st]():
            log(f"skip {st} (outputs exist; --force {st} to re-run)")
            continue
        STAGES[st]()
        gc.collect()


if __name__ == "__main__":
    main()
