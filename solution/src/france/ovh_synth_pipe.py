"""France overhaul A-synth, part 2: fidelity test of the synthetic generator on US / India (where real labels exist).

Stages (each is its own process; the `build` stage re-points the v1 loaders to a synthetic data directory):
  build   U [--tag T]  : synthetic universe from the REAL S1 of train universe U (US_A or IN; every fold, as queries,
                         exactly like the real universe) + its ghost S1 clusters + orphans/decoys at U's measured counts
                         -> normalizer (src/normalize) -> normx (src/v1/candidates.build_normx) -> DEFAULT_CONFIG
                         blocking (src/v1/candidates.make_candidates) -> build_context over all pairs -> the REAL v1.1
                         pruner (data_cache/v1/p/pruner_full.txt, thr 0.03, cap 10) -> v1 pair features of the kept
                         pairs (all queries) -> real v1.1 stage-1/stage-2 scores (mirror check).
                         Work dir data_cache/fr/ovh/syn_<T>/ (rows.parquet = kept pairs with every matcher column,
                         y from the synthetic truth, fold from the split; mirror.parquet; truth.parquet).
  train   [--tags ...] : stage-1 (v1.1 recipe: 72 features, v1 params, early stop on 5% held-out training queries,
                         4 OOF fold models by fold id) + stage-2 (A3 recipe) trained on SYNTHETIC rows of train-role
                         (folds 1-4) queries only.  Models -> data_cache/fr/ovh/model_<name>/.
  eval    --model M    : the synthetic-trained model on the REAL val fold 0 (cached v1.1 kept rows at t03, identical
                         candidates), two-tau per country tuned on full fold 0 (exact scorer) + held-out half; and on
                         the synthetic val (fold 0 queries of the synthetic universes).
  mirror               : real v1.1 on synthetic val (fold 0 of every built universe): tuned and at v1.1's thresholds.
  psi                  : feature-distribution comparison synthetic vs real (fold 0 kept pairs, per class): PSI / KS.
Protocol: training rows = folds 1-4 queries only; fold 0 is only scored.  The real v1.1 models were trained on folds 1-4.
Log: eda_outputs/07_france_overhaul/a_synth.log (one line per run).  Numbers: eda_outputs/07_france_overhaul/
a_synth_results.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("V11_THREADS", "12")
os.environ.setdefault("POLARS_MAX_THREADS", "12")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import psutil  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data_cache"
OVH = CACHE / "fr" / "ovh"
OUTD = ROOT / "eda_outputs" / "07_france_overhaul"
OUTD.mkdir(parents=True, exist_ok=True)
LOG = OUTD / "a_synth.log"
RES = OUTD / "a_synth_results.json"
UNIV_COUNTRY = {"US_A": "US", "US_B": "US", "IN": "India", "FR": "France"}
OP_THR = 0.03
REAL_P = CACHE / "v1" / "p"          # real v1.1 work dir (pruner_full.txt, op_t03/ models, rows_<U>.parquet)


# ---------------------------------------------------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------------------------------------------------
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(*a):
    print(f"[{now()}]", *a, flush=True)


class Mem:
    def __init__(self):
        self.peak = 0.0
        self._stop = False

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _loop(self):
        p = psutil.Process()
        while not self._stop:
            try:
                rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
                self.peak = max(self.peak, rss / 1e9)
            except Exception:
                pass
            time.sleep(0.5)

    def __exit__(self, *a):
        self._stop = True


class Run:
    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def __enter__(self):
        self.start, self.t0 = now(), time.time()
        self.mem = Mem().__enter__()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        self.mem.__exit__()
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{self.start} | {now()} | {sec:.0f}s | {self.what} | {status} | {nums} | out: "
                    f"{', '.join(self.outs) if self.outs else '-'} | peak_rss {self.mem.peak:.1f}G\n")
        say("END", self.what, status, f"{sec:.0f}s")
        return False


def res_set(path: list[str], value):
    r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    d = r
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value
    RES.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def syn_dir(tag: str) -> Path:
    return OVH / f"syn_{tag}"


# ---------------------------------------------------------------------------------------------------------------------
# build: synthetic universe -> v1.1 production path (real pruner) -> kept rows with features + mirror scores
# ---------------------------------------------------------------------------------------------------------------------
def patch_paths(d: Path):
    """Point every v1 loader that reads data_cache/norm_test_* / test_* / v1/normx_test_* to the synthetic dir."""
    import src.baseline_v0 as B0
    import src.baseline_v1 as V
    from src.v1 import candidates as C
    from src.v1 import features as XF
    from src.v1 import pruner as PR
    (d / "v1").mkdir(parents=True, exist_ok=True)
    B0.CACHE = d
    V.CACHE, V.V1 = d, d / "v1"
    C.CACHE, C.V1 = d, d / "v1"
    XF.CACHE = d
    PR.V1 = d / "v1"


def fold_table(U: str, s1_ids: pl.Series | None = None) -> pl.DataFrame:
    """s1_id -> fold.  Train universes: the fixed split.  FR (synthetic France from TEST France S1): a hash fold
    (fold 0 = 20 % synthetic-France-val, folds 1-4 = 80 % synthetic-France-train)."""
    if U == "FR":
        return s1_ids.to_frame("s1_id").with_columns(fold=(pl.col("s1_id").hash(seed=7) % 5).cast(pl.Int16))
    return pl.read_parquet(ROOT / "eda_outputs" / "val_split_s1_ids.parquet", columns=["s1_id", "fold"])


def universe_inputs_fr():
    """Synthetic France universe: ALL test France S1 as queries; orphan counts so that the synthetic pool has the
    real France test pool size per source (1,434,993 records; matches ~3.46 / S1 by the same generator)."""
    raw = pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "business_name", "business_address",
                                                              "country"]).filter(pl.col("country") == "France")
    st = pl.read_parquet(CACHE / "norm_test_s1.parquet", columns=["entity_id", "state_code"])
    s1 = raw.join(st, on="entity_id", how="left").sort("entity_id")
    n_pool = {src: pl.read_parquet(CACHE / f"test_{src.lower()}.parquet", columns=["country"]).filter(
        pl.col("country") == "France").height for src in ("S2", "S3")}
    rates = json.loads((OVH / "synth_rates_train.json").read_text(encoding="utf-8"))["structure"]["n_s2_n_s3"]
    m2 = sum(a * w for a, b, w in rates["US"]) * s1.height
    m3 = sum(b * w for a, b, w in rates["US"]) * s1.height
    n_orph = {"S2": max(0, int(n_pool["S2"] - m2)), "S3": max(0, int(n_pool["S3"] - m3))}
    return s1, None, n_orph, 0.0, None


def universe_inputs(U: str):
    if U == "FR":
        return universe_inputs_fr()
    """Real S1 of universe U (all roles), its ghost S1 (donors of clusters present without their S1), orphan counts
    and +K decoy density of the real universe (all label-free counts of the split)."""
    from src.france import ovh_synth as G
    rates = json.loads(G.RATES.read_text(encoding="utf-8"))
    uinfo = rates["structure"]["universe"][U]
    sp = pl.read_parquet(ROOT / "eda_outputs" / "val_split_s1_ids.parquet",
                         columns=["s1_id", "universe", "donor_to"])
    raw = pl.read_parquet(CACHE / "train_s1.parquet", columns=["entity_id", "business_name", "business_address",
                                                               "country"])
    st = pl.read_parquet(CACHE / "norm_train_s1.parquet", columns=["entity_id", "state_code"])
    ids = sp.filter(pl.col("universe") == U).select(pl.col("s1_id").alias("entity_id"))
    gids = sp.filter(pl.col("donor_to") == U).select(pl.col("s1_id").alias("entity_id"))
    s1 = raw.join(ids, on="entity_id", how="semi").join(st, on="entity_id", how="left").sort("entity_id")
    gh = raw.join(gids, on="entity_id", how="semi").join(st, on="entity_id", how="left")
    n_orph = {"S2": int(uinfo.get("S2_orphan", 0)), "S3": int(uinfo.get("S3_orphan", 0))}
    # foreign base S1: the US universes hold 79.3 % of ALL US orphans, half of which were generated around the other
    # half's S1 (absent from the universe); India's universe is natural (every India S1 present)
    other = {"US_A": "US_B", "US_B": "US_A"}.get(U)
    fr = raw.join(sp.filter(pl.col("universe") == other).select(pl.col("s1_id").alias("entity_id")), on="entity_id",
                  how="semi").join(st, on="entity_id", how="left") if other else None
    return s1, gh, n_orph, float(uinfo["plusK_decoys_per_s1"]), fr


def stage_build(U: str, tag: str, seed: int = 0, n_jobs: int = 10, keep_inputs: bool = False,
                profile_overlay: str | None = None, limit: int | None = None):
    from src.france import ovh_synth as G
    from src import normalize as N
    country = UNIV_COUNTRY[U]
    d = syn_dir(tag)
    d.mkdir(parents=True, exist_ok=True)
    info: dict = {"universe": U, "tag": tag, "seed": seed}
    resume = (d / "cand.parquet").exists() and (d / "truth.parquet").exists() and         (d / "v1" / "normx_test_s3.parquet").exists()
    if resume:   # a previous run of this tag died after blocking: reuse its inputs and candidates
        s1 = pl.read_parquet(d / "test_s1.parquet")
        prev = json.loads(RES.read_text(encoding="utf-8")).get("build", {}).get(tag, {}) if RES.exists() else {}
        info.update({k: v for k, v in prev.items() if k == "gen"}, resumed=True)
    # 1. generate --------------------------------------------------------------------------------------------------
    if not resume:
      with Run(f"[{tag}] generate synthetic S2/S3 for universe {U} (real S1 of every fold as queries, ghosts, "
             f"orphans + +K decoys at the real universe's counts)") as r:
        s1, gh, n_orph, dec, foreign = universe_inputs(U)
        if limit:   # smoke runs: a proportional slice of the universe
            fr = limit / s1.height
            s1 = s1.sample(n=limit, seed=seed).sort("entity_id")
            gh = gh.sample(fraction=fr, seed=seed)
            n_orph = {k: int(v * fr) for k, v in n_orph.items()}
        prof = G.load_profile(country, overlay=profile_overlay)
        prof["orphan"]["foreign_share"] = 0.5 if foreign is not None else 0.0
        (d / "profile.json").write_text(json.dumps(prof, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
        recs, st = G.generate_universe(s1, country, prof, ghost_s1=gh, n_orphans=n_orph, decoys_per_s1=dec,
                                       seed=seed, n_jobs=n_jobs, foreign_s1=foreign)
        s1.select("entity_id", "business_name", "business_address", "country").write_parquet(d / "test_s1.parquet")
        for src in ("S2", "S3"):
            recs.filter(pl.col("src") == src).select("entity_id", "business_name", "business_address", "country") \
                .write_parquet(d / f"test_{src.lower()}.parquet")
        recs.select("entity_id", "src", "owner_s1", "kind").write_parquet(d / "records_meta.parquet")
        truth = recs.filter(pl.col("kind") == "match").select(pl.col("owner_s1").alias("s1_id"),
                                                                pl.col("entity_id").alias("rec_id"),
                                                                pl.col("src"))
        truth.write_parquet(d / "truth.parquet")
        info["gen"] = st
        r.nums.update(**st, truth_pairs=truth.height, pairs_per_s1=truth.height / s1.height)
        r.outs.append(rel(d))
    # 2. normalize (S1: identical rows of the norm cache; S2/S3: src/normalize default hook as 03n) -------------------
    if not resume:
      with Run(f"[{tag}] normalize synthetic S2/S3 (src/normalize.normalize_records, default hook = 03n) + normx") as r:
        ns1 = pl.read_parquet(CACHE / ("norm_test_s1.parquet" if U == "FR" else "norm_train_s1.parquet")).join(
            s1.select("entity_id"), on="entity_id", how="semi").sort("entity_id")
        assert ns1["entity_id"].equals(s1["entity_id"])
        ns1.write_parquet(d / "norm_test_s1.parquet")
        for src in ("s2", "s3"):
            raw = pl.read_parquet(d / f"test_{src}.parquet")
            nrm = N.normalize_records(raw)
            assert nrm["entity_id"].equals(raw["entity_id"])
            nrm.write_parquet(d / f"norm_test_{src}.parquet")
            r.nums[f"{src}_rows"] = nrm.height
        patch_paths(d)
        from src.v1 import candidates as C
        for src in ("s1", "s2", "s3"):
            stx = C.build_normx("test", src)
            r.nums[f"normx_{src}_sec"] = stx["sec"]
            r.nums[f"normx_{src}_oov"] = stx["indic_oov_ge1"]
    # 3. blocking + context + pruner + features + mirror scores ------------------------------------------------------
    patch_paths(d)
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.v1 import candidates as C
    from src.v1 import features as XF
    from src.v1 import pruner as PR
    from src.v1 import stage2 as S2
    import lightgbm as lgb
    with Run(f"[{tag}] blocking (DEFAULT_CONFIG, all {s1.height:,} S1) -> build_context -> real v1.1 pruner "
             f"(thr {OP_THR}, cap 10) -> v1 pair features of kept pairs -> real v1.1 stage-1/2 (mirror)") as r:
        tm: dict = {}
        t0 = time.time()
        if resume:
            cand = pl.read_parquet(d / "cand.parquet")
            bst = {"hub_filter_dropped_pairs": -1}
        else:
            q, p = C.test_frames(country)
            cand, bst = C.make_candidates(q, p, tag=f"ovh_{tag}", max_q=C.MAX_Q.get(country, C.MAX_Q_DEFAULT))
            cand = C._finish(cand, q, p).drop("q", "r")
            del q, p
            gc.collect()
            cand.write_parquet(d / "cand.parquet", compression="zstd")
        tm["blocking_s"] = time.time() - t0
        truth = pl.read_parquet(d / "truth.parquet")
        fold = fold_table(U, s1["entity_id"])
        if U == "FR":
            fold.write_parquet(d / "folds.parquet")
        cand = (cand.join(truth.select("s1_id", "rec_id").with_columns(y=pl.lit(1, pl.Int8)), on=["s1_id", "rec_id"],
                          how="left").with_columns(pl.col("y").fill_null(0).cast(pl.Int8))
                .join(fold, on="s1_id", how="left"))
        r.nums.update(pairs_union=cand.height, union_per_s1=cand.height / s1.height,
                      true_in_union=int(cand["y"].sum()), truth=truth.height,
                      pair_recall_union=int(cand["y"].sum()) / truth.height,
                      hub_dropped=bst["hub_filter_dropped_pairs"])
        t0 = time.time()
        s1f, pool = V.frames_test(country)
        s1f = PR.attach_keys(s1f, "test", ("s1",))
        pool = PR.attach_keys(pool, "test", ("s2", "s3"))
        c = V.build_context(cand, s1f, pool)
        tm["context_s"] = time.time() - t0
        del cand
        gc.collect()
        pr_m = lgb.Booster(model_file=str(REAL_P / "pruner_full.txt"))
        opd = REAL_P / "op_t03"
        m1 = lgb.Booster(model_file=str(opd / "s1_full.txt"))
        m2 = lgb.Booster(model_file=str(opd / "s2_model.txt"))
        # pruner inputs of a subsample of training queries (for an optional synthetic pruner)
        kc = V11.prune_context(c, s1f, pool, pr_m, OP_THR, tm)
        sub_q = (s1f.select(pl.col("q").cast(pl.Int32), pl.col("entity_id").alias("s1_id")).join(fold, on="s1_id")
                 .filter(pl.col("fold") >= 1))
        sub_q = sub_q.sample(n=min(100_000, sub_q.height), seed=seed).select("q")
        cp = c.join(sub_q, on="q", how="semi")
        codes = PR.encode(s1f, pool)
        eq = PR.eq_features(cp["q"].to_numpy().astype(np.int64), cp["r"].to_numpy().astype(np.int64), codes,
                            [f for f in V11.PRUNER_FEATS if f in PR.ALL_EQ])
        Xp = PR.matrix(cp, eq, V11.PRUNER_FEATS)
        pdf = pl.DataFrame(Xp, schema=V11.PRUNER_FEATS).with_columns(
            s1_id=s1f["entity_id"].gather(cp["q"]), rec_id=pool["entity_id"].gather(cp["r"]), y=cp["y"],
            fold=cp["fold"])
        pdf.write_parquet(d / "pruner_rows_sub.parquet", compression="zstd")
        r.nums["pruner_rows_sub"] = pdf.height
        del cp, eq, Xp, pdf, codes
        # union-level stats (label from the synthetic truth) before dropping c
        r.nums.update(kept=kc.height, kept_per_s1=kc.height / s1f.height, true_kept=int(kc["y"].sum()),
                      pair_recall_kept=int(kc["y"].sum()) / truth.height)
        del c
        gc.collect()
        t0 = time.time()
        xs1, xpool = XF.prepare(*XF.load_test_frames(country))
        recs = V.load_recs("test", pool["entity_id"].gather(kc["r"]))
        tm["entity_prep_s"] = time.time() - t0
        cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC + V.DIAG))
        outs, rows = [], []
        for i, cc in enumerate(V.query_chunks(kc, 60_000)):
            F = V.featurize(cc, s1f, pool, xs1, xpool)
            F = F.with_columns(y=cc["y"], fold=cc["fold"], pp=cc["pp"], rk_pp=cc["rk_pp"])
            rows.append(F.select("s1_id", "rec_id", "y", "fold", "pp", "rk_pp", *cols))
            F = F.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(F, V.L2_FEATS)), dtype=pl.Float64))
            x = V.s2_input(F.filter(pl.col("p") >= V.P_FLOOR))
            f2 = S2.s2_features(x, recs)
            f2 = f2.select("s1_id", "rec_id", p2=pl.Series(V.predict_np(m2, V.to_matrix(f2, V.L3_FEATS))))
            o = (F.select("s1_id", "rec_id", "y", "fold", pl.col("p").alias("p1"))
                 .join(f2, on=["s1_id", "rec_id"], how="left", maintain_order="left")
                 .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2"))
                               .otherwise(pl.col("p1") * 1e-3)))
            outs.append(o)
            say(f"  chunk {i}: {F.height:,} kept pairs")
            del F, f2, x, o
            gc.collect()
        pl.concat(rows).write_parquet(d / "rows.parquet", compression="zstd")
        pl.concat(outs).write_parquet(d / "mirror.parquet", compression="zstd")
        tm["features_and_scores_s"] = time.time() - t0
        r.nums.update(**{k: round(v, 1) for k, v in tm.items()})
        r.outs += [rel(d / "rows.parquet"), rel(d / "mirror.parquet"), rel(d / "pruner_rows_sub.parquet")]
        info["build"] = dict(r.nums)
    res_set(["build", tag], info)
    (d / "cand.parquet").unlink(missing_ok=True)    # own temporary (resume point only)
    if not keep_inputs:
        # the raw / norm / normx inputs are regenerable from the seed; keep only what the later stages read
        # (records_meta, truth, rows, mirror, pruner rows, norm/normx of S2/S3 for stage-2 record strings)
        pass


# ---------------------------------------------------------------------------------------------------------------------
# helpers shared by train / eval
# ---------------------------------------------------------------------------------------------------------------------
def load_syn_recs(tag: str, rec_ids: pl.Series | None = None) -> pl.DataFrame:
    """= baseline_v1.load_recs for a synthetic directory (record strings for stage-2 record-vs-record features)."""
    from src.v1 import stage2 as S2
    d = syn_dir(tag)
    frames = []
    for s in ("s2", "s3"):
        n = pl.read_parquet(d / f"norm_test_{s}.parquet",
                            columns=["entity_id", "addr_clean", "addr_tokens", "house_number", "legal_form",
                                     "addr_numbers"])
        x = pl.read_parquet(d / "v1" / f"normx_test_{s}.parquet", columns=["entity_id", "name_latin"])
        assert n["entity_id"].equals(x["entity_id"])
        f = n.hstack(x.drop("entity_id")).rename({"entity_id": "rec_id"}).with_columns(src=pl.lit(s.upper()))
        if rec_ids is not None:
            f = f.join(rec_ids.unique().to_frame("rec_id"), on="rec_id", how="semi")
        frames.append(f)
    return pl.concat(frames).select(S2.REC_COLS).with_columns(
        pl.col("name_latin", "addr_clean", "addr_tokens", "house_number", "legal_form", "addr_numbers").fill_null(""))


def syn_ents(tag: str, role: str) -> pl.DataFrame:
    """Entities of a synthetic universe: s1_id, country, universe(tag), fold, t (synthetic truth count)."""
    d = syn_dir(tag)
    U = json.loads(RES.read_text(encoding="utf-8"))["build"][tag]["universe"]
    if U == "FR":
        sp = pl.read_parquet(d / "folds.parquet").with_columns(universe=pl.lit("FR"), country=pl.lit("France"))
    else:
        sp = pl.read_parquet(ROOT / "eda_outputs" / "val_split_s1_ids.parquet",
                             columns=["s1_id", "universe", "fold", "country"]).filter(pl.col("universe") == U)
    sp = sp.filter(pl.col("fold") == 0) if role == "val" else sp.filter(pl.col("fold") >= 1)
    t = pl.read_parquet(d / "truth.parquet").group_by("s1_id").len("t")
    return (sp.join(t, on="s1_id", how="left").with_columns(pl.col("t").fill_null(0).cast(pl.Int64),
                                                             universe=pl.lit(tag)))


def tune_country(pairs: pl.DataFrame, ents: pl.DataFrame, truth: pl.DataFrame, fixed: tuple | None = None) -> dict:
    """Two-tau tuning on the entities' grid (baseline_v0.grid_f), exact scorer at the chosen point."""
    import src.baseline_v0 as B0
    if fixed is None:
        bp = B0.best_policies(B0.grid_f(B0.entity_arrays(pairs, ents)))
        t1, t2 = bp["tau1"], bp["tau2"]
    else:
        t1, t2 = fixed
    f, pe = B0.exact_score(pairs, ents, truth, t1, t2)
    return {"f": f, "tau1": t1, "tau2": t2, "n": ents.height}


# ---------------------------------------------------------------------------------------------------------------------
# mirror: real v1.1 on synthetic val
# ---------------------------------------------------------------------------------------------------------------------
V11_TAU = {"US": (0.58, 0.75), "India": (0.49, 0.73), "pooled": (0.49, 0.74), "France": (0.49, 0.74)}


def stage_mirror(tags: list[str]):
    with Run(f"mirror: real v1.1 (op t03 models) on synthetic val (fold 0 queries of {tags}): tuned two-tau and "
             f"v1.1's own thresholds (exact scorer)") as r:
        out = {}
        for tag in tags:
            e = syn_ents(tag, "val")
            c = e["country"][0]
            truth = pl.read_parquet(syn_dir(tag) / "truth.parquet").join(e.select("s1_id"), on="s1_id", how="semi")
            m = pl.read_parquet(syn_dir(tag) / "mirror.parquet").join(e.select("s1_id"), on="s1_id", how="semi")
            res = {"tuned": tune_country(m, e, truth), "v11_tau": tune_country(m, e, truth, V11_TAU[c]),
                   "pooled_tau": tune_country(m, e, truth, V11_TAU["pooled"]),
                   "stage1_only_tuned": tune_country(m.select("s1_id", "rec_id", "y", pl.col("p1").alias("p")), e,
                                                     truth)}
            ceil = m.filter(pl.col("y") == 1)
            from src.scorer import per_entity_f05
            res["ceiling"] = float(per_entity_f05(ceil, truth, e.select("s1_id"))["f"].mean())
            res["cands_per_s1"] = m.height / e.height
            out[tag] = res
            r.nums.update({f"{tag}_tuned": res["tuned"]["f"], f"{tag}_v11tau": res["v11_tau"]["f"],
                           f"{tag}_ceiling": res["ceiling"], f"{tag}_cands": res["cands_per_s1"],
                           f"{tag}_tau": f"{res['tuned']['tau1']}/{res['tuned']['tau2']}"})
        res_set(["mirror"], out)


# ---------------------------------------------------------------------------------------------------------------------
# train: stage-1 + stage-2 on synthetic training rows (folds 1-4 queries of the synthetic universes)
# ---------------------------------------------------------------------------------------------------------------------
def stage_train(tags: list[str], name: str, n_q: int = 200_000, seed: int = 0, extra_real: bool = False):
    import lightgbm as lgb
    import src.baseline_v1 as V
    from src.v1 import run_stage2 as RS
    from src.v1 import stage2 as S2
    md = OVH / f"model_{name}"
    md.mkdir(parents=True, exist_ok=True)
    L2, L3 = V.L2_FEATS, V.L3_FEATS
    cols = list(dict.fromkeys(L2 + V.T1Q_SRC))
    with Run(f"[{name}] stage-1 on SYNTHETIC rows ({tags}, {n_q:,} train-role queries per universe), v1 params, "
             f"early stop on 5% held-out training queries + 4 OOF fold models") as r:
        parts = []
        for tag in tags:
            e = syn_ents(tag, "train").select("s1_id").sort("s1_id").sample(n=n_q, seed=seed)
            x = pl.scan_parquet(syn_dir(tag) / "rows.parquet").filter(pl.col("fold") >= 1).select(
                ["s1_id", "rec_id", "y", "fold"] + cols).collect().join(e, on="s1_id", how="semi")
            parts.append(x.with_columns(tag=pl.lit(tag)))
        if extra_real:   # + v1.1's own real training rows (400K train-role queries, t03 kept set, OOF-pruned)
            import src.baseline_v11 as V11
            xr = V11.load_op_rows("t03", "train", cols).select(["s1_id", "rec_id", "y", "fold"] + cols)
            parts.append(xr.with_columns(tag=pl.lit("REAL")))
            r.nums["real_rows"] = xr.height
        tr = pl.concat(parts, how="vertical_relaxed")
        del parts
        X = V.to_matrix(tr, L2)
        y = tr["y"].to_numpy().astype(np.float32)
        fold = tr["fold"].to_numpy()
        params = V.lgb_params()
        hold = tr.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = tr["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        r.nums.update(rows=X.shape[0], queries=tr["s1_id"].n_unique(), pos=int(y.sum()), pos_rate=float(y.mean()))
        full = lgb.Dataset(X, y, feature_name=L2, free_raw_data=False, params=params).construct()
        m = lgb.train(params, full.subset(np.flatnonzero(~ho).astype(np.int32)), 4000,
                      valid_sets=[full.subset(np.flatnonzero(ho).astype(np.int32))],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        best = m.best_iteration or 4000
        m.save_model(str(md / "s1_full.txt"))
        r.nums.update(best_iter=best, holdout_logloss=float(m.best_score["valid_0"]["binary_logloss"]))
        pl.DataFrame({"feature": L2, "gain": m.feature_importance("gain", iteration=best)}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True).write_csv(
            md / "importance_s1.csv")
        p = np.full(X.shape[0], np.nan, np.float32)
        for k in (1, 2, 3, 4):
            mk = lgb.train(params, full.subset(np.flatnonzero(fold != k).astype(np.int32)), best)
            te = fold == k
            p[te] = V.predict_np(mk, X[te])
        assert not np.isnan(p).any()
        from sklearn.metrics import roc_auc_score
        r.nums["oof_auc"] = float(roc_auc_score(y, p))
        oof = tr.select("s1_id", "rec_id", "y", "fold", "tag").with_columns(p=pl.Series(p))
        oof.write_parquet(md / "oof.parquet")
        del full, X
        gc.collect()
    with Run(f"[{name}] stage-2 features on the OOF stage-1 scores (synthetic record strings) + stage-2 train "
             f"(A3 recipe, lr 0.04)") as r:
        s2p = []
        for tag in tags + (["REAL"] if extra_real else []):
            k = oof.filter((pl.col("tag") == tag) & (pl.col("p") >= V.P_FLOOR))
            x = k.join(tr.filter(pl.col("tag") == tag).select(["s1_id", "rec_id"] + cols), on=["s1_id", "rec_id"],
                       how="left")
            recs = V.load_recs("train", x["rec_id"]) if tag == "REAL" else load_syn_recs(tag, x["rec_id"])
            s2p.append(S2.s2_features(V.s2_input(x), recs))
            del x, recs
        s2t = pl.concat(s2p, how="vertical_relaxed")
        m2, best2 = RS.train_s2(s2t, L3, params={"learning_rate": 0.04, "num_threads": V.N_THREADS},
                                max_rounds=4000)
        m2.save_model(str(md / "s2_model.txt"))
        r.nums.update(rows=s2t.height, pos=int(s2t["y"].sum()), best_iter=best2)
        r.outs += [rel(md)]
    res_set(["models", name], {"tags": tags, "n_q": n_q, "extra_real": extra_real})


# ---------------------------------------------------------------------------------------------------------------------
# eval: a model on REAL val (fold 0, cached v1.1 kept rows at t03) and on synthetic val
# ---------------------------------------------------------------------------------------------------------------------
def score_real_val(m1, m2) -> pl.DataFrame:
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.v1 import stage2 as S2
    va = V11.load_op_rows("t03", "val", V.L2_FEATS)
    pv = V.predict_np(m1, V.to_matrix(va, V.L2_FEATS))
    vp = va.select("s1_id", "rec_id", "y", "universe", "country", "sub", "t").with_columns(p=pl.Series(pv))
    k = vp.filter(pl.col("p") >= V.P_FLOOR).select("s1_id", "rec_id", "y", "universe", "country", "sub", "p")
    x = V11._rows_for(k, V.L2_FEATS + V.T1Q_SRC)
    recs = V.load_recs("train", x["rec_id"])
    f = S2.s2_features(V.s2_input(x), recs)
    p2 = V.predict_np(m2, V.to_matrix(f, V.L3_FEATS))
    s2 = f.select("s1_id", "rec_id", "y", p1="p").with_columns(p2=pl.Series(p2))
    return V.l3_scores(vp.select("s1_id", "rec_id", "y", "p"), s2), vp


def stage_eval(name: str, tags: list[str]):
    import lightgbm as lgb
    import src.baseline_v1 as V
    from src.split import truth_pairs
    from src.v1 import run_stage2 as RS
    md = OVH / f"model_{name}"
    m1 = lgb.Booster(model_file=str(md / "s1_full.txt"))
    m2 = lgb.Booster(model_file=str(md / "s2_model.txt"))
    with Run(f"[{name}] synthetic-trained model on the REAL val fold 0 (v1.1 kept candidates at t03, 4.57/S1), "
             f"two-tau per country tuned on full fold 0 (exact scorer) + held-out half") as r:
        e = V.val_ents()
        truth = truth_pairs(e.select("s1_id"))
        pairs, vp = score_real_val(m1, m2)
        pairs = pairs.join(e.select("s1_id"), on="s1_id", how="semi")
        out = RS.full_eval(pairs, f"synthetic-trained {name}", truth, e, detail=False)
        out["heldout"] = RS.heldout_half(pairs, truth, f"synthetic-trained {name}")
        s1o = RS.full_eval(vp.select("s1_id", "rec_id", "y", "p"), f"synthetic-trained {name} stage-1 only", truth,
                           e, detail=False)
        out["stage1_only"] = {k: s1o[k] for k in ("mix", "US", "India", "US_A", "US_B")}
        # at v1.1's own thresholds (calibration transfer)
        fixed = {"US": dict(tau1=V11_TAU["US"][0], tau2=V11_TAU["US"][1], tau=V11_TAU["US"][0]),
                 "India": dict(tau1=V11_TAU["India"][0], tau2=V11_TAU["India"][1], tau=V11_TAU["India"][0])}
        rf = RS.tune(pairs, e, truth, f"{name} at v1.1 thresholds", fixed=fixed)
        rf.pop("_pe", None)
        out["at_v11_tau"] = RS.summarize(rf)
        pairs.write_parquet(md / "realval_scores.parquet")
        res_set(["eval", name, "real_val"], out)
        r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], US_A=out["US_A"], US_B=out["US_B"],
                      tau_US=str(out["tau_US"]), tau_India=str(out["tau_India"]),
                      heldout_applied_sub23=out["heldout"]["applied_sub23"]["mix"],
                      stage1_only_mix=out["stage1_only"]["mix"], at_v11_tau_mix=out["at_v11_tau"]["mix"],
                      gap_vs_v11=out["mix"] - 0.98410)
    with Run(f"[{name}] synthetic-trained model on SYNTHETIC val (fold 0 queries of {tags})") as r:
        import src.baseline_v1 as V
        from src.v1 import stage2 as S2
        res = {}
        for tag in tags:
            e = syn_ents(tag, "val")
            truth = pl.read_parquet(syn_dir(tag) / "truth.parquet").join(e.select("s1_id"), on="s1_id", how="semi")
            cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
            x = pl.scan_parquet(syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(
                ["s1_id", "rec_id", "y"] + cols).collect()
            x = x.with_columns(p=pl.Series(V.predict_np(m1, V.to_matrix(x, V.L2_FEATS))))
            k = x.filter(pl.col("p") >= V.P_FLOOR)
            recs = load_syn_recs(tag, k["rec_id"])
            f = S2.s2_features(V.s2_input(k), recs)
            s2 = f.select("s1_id", "rec_id", "y", p1="p").with_columns(
                p2=pl.Series(V.predict_np(m2, V.to_matrix(f, V.L3_FEATS))))
            sc = V.l3_scores(x.select("s1_id", "rec_id", "y", "p"), s2)
            c = e["country"][0]
            res[tag] = {"tuned": tune_country(sc, e, truth), "v11_tau": tune_country(sc, e, truth, V11_TAU[c])}
            r.nums[f"{tag}_tuned"] = res[tag]["tuned"]["f"]
        res_set(["eval", name, "syn_val"], res)


# ---------------------------------------------------------------------------------------------------------------------
# psi: synthetic vs real feature distributions (fold 0 kept pairs; per class)
# ---------------------------------------------------------------------------------------------------------------------
def psi_ks(a: np.ndarray, b: np.ndarray, bins: int = 10) -> tuple[float, float]:
    """PSI of b (synthetic) against a (real) on a's quantile bins; KS statistic."""
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    qs = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
    ia = np.searchsorted(qs, a, side="right")
    ib = np.searchsorted(qs, b, side="right")
    pa = np.bincount(ia, minlength=len(qs) + 1) / len(a)
    pb = np.bincount(ib, minlength=len(qs) + 1) / len(b)
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
    psi = float(np.sum((pb - pa) * np.log(pb / pa)))
    grid = np.unique(np.concatenate([np.quantile(a, np.linspace(0, 1, 201)), np.quantile(b, np.linspace(0, 1, 201))]))
    ca = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return psi, float(np.max(np.abs(ca - cb)))


def stage_psi(tags: list[str], label: str):
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    feats = list(dict.fromkeys(V.L2_FEATS))
    with Run(f"psi [{label}]: synthetic vs real fold-0 kept pairs (t03), per class y=1 / y=0, PSI (real quantile "
             f"bins) + KS for {len(feats)} matcher features + kept/S1 + y rate") as r:
        rows = []
        for tag in tags:
            U = json.loads(RES.read_text(encoding="utf-8"))["build"][tag]["universe"]
            c = UNIV_COUNTRY[U]
            real = V11.load_op_rows("t03", "val", feats).filter(pl.col("universe") == U)
            syn = pl.scan_parquet(syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(
                ["s1_id", "rec_id", "y"] + feats).collect()
            base = {"tag": tag, "country": c}
            n_r, n_s = real["s1_id"].n_unique(), syn["s1_id"].n_unique()
            rows.append(dict(base, feature="_kept_per_s1", cls="all", real=real.height / n_r, syn=syn.height / n_s,
                             psi=None, ks=None))
            rows.append(dict(base, feature="_pos_rate", cls="all", real=float(real["y"].mean()),
                             syn=float(syn["y"].mean()), psi=None, ks=None))
            for cls in (1, 0):
                a = real.filter(pl.col("y") == cls)
                b = syn.filter(pl.col("y") == cls)
                for f in feats:
                    va = a[f].cast(pl.Float64).to_numpy()
                    vb = b[f].cast(pl.Float64).to_numpy()
                    psi, ks = psi_ks(va, vb)
                    rows.append(dict(base, feature=f, cls=str(cls), real=float(np.nanmean(va)),
                                     syn=float(np.nanmean(vb)), psi=psi, ks=ks))
            del real, syn
            gc.collect()
            # adversarial check: can a classifier tell synthetic from real kept pairs? (3-fold CV AUC, per class)
            import lightgbm as lgb
            from sklearn.metrics import roc_auc_score
            real2 = V11.load_op_rows("t03", "val", feats).filter(pl.col("universe") == U)
            syn2 = pl.scan_parquet(syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(
                ["s1_id", "y"] + feats).collect()
            # r_indeg_rel = in-degree / (pairs / pool size) lives on a universe-specific discrete lattice: a tree can
            # tell the two universes apart from the lattice alone (it3: AUC 0.9999, 98 % of the gain), so the
            # adversarial check drops it (its distribution is compared by PSI above)
            afeats = [f for f in feats if f != "r_indeg_rel"]
            for cls in (1, 0):
                a = real2.filter(pl.col("y") == cls).select(["s1_id"] + afeats)
                b = syn2.filter(pl.col("y") == cls).select(["s1_id"] + afeats)
                n = min(a.height, b.height, 200_000)
                a, b = a.sample(n, seed=0), b.sample(n, seed=0)
                X = np.vstack([V.to_matrix(a, afeats), V.to_matrix(b, afeats)])
                yy = np.r_[np.zeros(n), np.ones(n)]
                g = np.r_[np.arange(n) % 3, np.arange(n) % 3]
                pr = np.zeros(len(yy))
                gain = np.zeros(len(afeats))
                for k in range(3):
                    m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200,
                                       verbose=-1, num_threads=12, seed=0),
                                  lgb.Dataset(X[g != k], yy[g != k], feature_name=afeats), 150)
                    pr[g == k] = m.predict(X[g == k])
                    gain += m.feature_importance("gain")
                auc = float(roc_auc_score(yy, pr))
                top = sorted(zip(afeats, gain / gain.sum()), key=lambda t: -t[1])[:8]
                rows.append(dict(base, feature="_adv_auc", cls=str(cls), real=None, syn=None, psi=auc, ks=None))
                r.nums[f"{tag}_adv_auc_y{cls}"] = auc
                r.nums[f"{tag}_adv_top_y{cls}"] = ", ".join(f"{f}:{v:.2f}" for f, v in top[:5])
                del X
            del real2, syn2
        tab = pl.DataFrame(rows)
        path = OUTD / f"a_synth_psi_{label}.csv"
        tab.write_csv(path)
        r.outs.append(rel(path))
        top = tab.filter(pl.col("psi").is_not_null() & (pl.col("feature") != "_adv_auc")).sort(
            "psi", descending=True).head(12)
        r.nums["top_psi"] = "; ".join(f"{a}/{b}/y{c}:{d:.3f}" for a, b, c, d in
                                      top.select("tag", "feature", "cls", "psi").iter_rows())
        res_set(["psi", label], tab.to_dicts())


# ---------------------------------------------------------------------------------------------------------------------
# pruner_syn: a pruner trained on SYNTHETIC union rows, applied to the REAL val union (fold 0) -> frontier vs the real
# pruner; optionally the fully synthetic pipeline (synthetic pruner + synthetic matcher) on real val
# ---------------------------------------------------------------------------------------------------------------------
def stage_pruner_syn(tags: list[str], name: str, with_matcher: bool = True):
    import lightgbm as lgb
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.split import truth_pairs
    from src.v1 import pruner as PR
    from src.v1 import run_stage2 as RS
    from src.v1 import stage2 as S2
    md = OVH / f"model_{name}"
    md.mkdir(parents=True, exist_ok=True)
    feats = list(V11.PRUNER_FEATS)
    with Run(f"[{name}] pruner on SYNTHETIC union rows ({tags}; 100K training queries each, 34 features, 600 x 63) "
             f"-> real val fold-0 union: frontier (cands/S1, F0.5 ceiling) vs the real v1.1 pruner") as r:
        parts = [pl.read_parquet(syn_dir(t) / "pruner_rows_sub.parquet") for t in tags]
        tr = pl.concat(parts, how="vertical_relaxed")
        X = tr.select(feats).to_numpy().astype(np.float32)
        y = tr["y"].to_numpy()
        m = PR.train(X, y, feats, V11.PRUNER_ROUNDS, V11.PRUNER_PARAMS)
        m.save_model(str(md / "pruner_syn.txt"))
        r.nums.update(train_rows=X.shape[0], pos_rate=float(y.mean()))
        del X, tr, parts
        gc.collect()
        e = V.val_ents()
        truth = truth_pairs(e.select("s1_id"))
        rows, frames = [], []
        for U in V11.UNIVERSES:
            keys, Xv, _ = V11.prune_inputs(U, "all", feats)
            va = (keys["fold"] == 0).to_numpy()
            k = keys.filter(pl.col("fold") == 0).select("s1_id", "rec_id", "y")
            Xv = Xv[va]
            k = k.with_columns(pp=pl.Series(PR.predict(m, Xv)))
            del Xv, keys
            gc.collect()
            real = pl.read_parquet(REAL_P / f"pp_{U}.parquet", columns=["s1_id", "rec_id", "fold", "pp"]).filter(
                pl.col("fold") == 0).select("s1_id", "rec_id", pp_real="pp")
            k = k.join(real, on=["s1_id", "rec_id"], how="left")
            frames.append(k.with_columns(universe=pl.lit(U)))
        df = pl.concat(frames)
        del frames
        eu = e.select("s1_id", "universe", "country", "t")
        for lab, col in (("synthetic pruner", "pp"), ("real v1.1 pruner", "pp_real")):
            x = df.select("s1_id", "rec_id", "y", pp=pl.col(col))
            x = x.with_columns(rk_pp=PR.rank_in_query(x))
            fr = V11.frontier(x, eu, truth, lab, thrs=(0.1, 0.05, 0.03, 0.01, 0.003))
            rows += fr
            if lab == "synthetic pruner":
                kept_syn = x.filter(PR.keep_expr(OP_THR, PR.CAP)).select("s1_id", "rec_id", "y")
        tab = pl.DataFrame(rows)
        tab.write_csv(OUTD / f"a_synth_pruner_frontier_{name}.csv")
        r.outs.append(rel(OUTD / f"a_synth_pruner_frontier_{name}.csv"))
        for x in rows:
            if x["thr"] == OP_THR:
                r.nums[f"{x['set']}@t03"] = f"{x['cands_per_s1']:.2f}/S1 ceil {x['ceil_mix']:.5f}"
        res_set(["pruner_syn", name], rows)
    if not with_matcher:
        return
    with Run(f"[{name}] FULLY synthetic pipeline on real val: synthetic pruner (t03) -> synthetic stage-1/2 "
             f"(model_{name}) on the kept real pairs (features from the cached v1 parts), tuned on fold 0") as r:
        m1 = lgb.Booster(model_file=str(md / "s1_full.txt"))
        m2 = lgb.Booster(model_file=str(md / "s2_model.txt"))
        cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC))
        xs = []
        for U in V11.UNIVERSES:
            xs.append(pl.scan_parquet(V11._parts(U)).filter(pl.col("fold") == 0).select(["s1_id", "rec_id"] + cols)
                      .join(kept_syn.lazy(), on=["s1_id", "rec_id"], how="inner").collect())
        va = pl.concat(xs, how="vertical_relaxed")
        del xs
        pv = V.predict_np(m1, V.to_matrix(va, V.L2_FEATS))
        va = va.with_columns(p=pl.Series(pv))
        k = va.filter(pl.col("p") >= V.P_FLOOR)
        recs = V.load_recs("train", k["rec_id"])
        f = S2.s2_features(V.s2_input(k), recs)
        s2 = f.select("s1_id", "rec_id", "y", p1="p").with_columns(
            p2=pl.Series(V.predict_np(m2, V.to_matrix(f, V.L3_FEATS))))
        pairs = V.l3_scores(va.select("s1_id", "rec_id", "y", "p"), s2)
        out = RS.full_eval(pairs, f"fully synthetic {name}", truth, e, detail=False)
        out["cands_per_s1"] = pairs.height / e.height
        res_set(["eval", name, "real_val_fully_synthetic"], out)
        r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], cands=out["cands_per_s1"],
                      tau_US=str(out["tau_US"]), tau_India=str(out["tau_India"]))


# ---------------------------------------------------------------------------------------------------------------------
# distractors: orphan composition of the synthetic universe vs the real universe (same measurement on both)
# ---------------------------------------------------------------------------------------------------------------------
PLUS_K = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]


def _orphan_profile(s1: pl.DataFrame, orph: pl.DataFrame) -> dict:
    """s1 / orph: entity_id, name_key, street_core, block_state, house_number.  Per-S1 rates of orphans at an S1
    street address + K with the same name key / the S1 name key + one token / another name, and key-sharing shares."""
    S = s1.with_columns(hn=pl.col("house_number").str.slice(0, 9).cast(pl.Int64, strict=False)).filter(
        pl.col("hn").is_not_null() & pl.col("street_core").is_not_null()).select(
        "street_core", "block_state", "hn", pl.col("name_key").alias("nk1"))
    O = orph.with_columns(hn=pl.col("house_number").str.slice(0, 9).cast(pl.Int64, strict=False)).filter(
        pl.col("hn").is_not_null() & pl.col("street_core").is_not_null()).select(
        "entity_id", "name_key", "street_core", "block_state", "hn")
    J = pl.concat([O.with_columns(hn=pl.col("hn") - K).join(S, on=["street_core", "block_state", "hn"]) for K in PLUS_K])
    J = J.with_columns(a=pl.col("name_key").str.split(" "), b=pl.col("nk1").str.split(" "))
    J = J.with_columns(ex=pl.col("a").list.set_difference(pl.col("b")).list.len(),
                       mi=pl.col("b").list.set_difference(pl.col("a")).list.len())
    J = J.with_columns(rel=pl.when(pl.col("name_key") == pl.col("nk1")).then(pl.lit("0equal"))
                       .when((pl.col("ex") == 1) & (pl.col("mi") == 0)).then(pl.lit("1plus1"))
                       .otherwise(pl.lit("2other")))
    best = J.sort("rel").unique("entity_id", keep="first")
    n1, no = s1.height, orph.height
    out = {f"plusK_{r[1:]}_per_s1": n / n1 for r, n in best.group_by("rel").len().iter_rows()}
    out["plusK_share_of_orphans"] = best.height / no
    out["orphans_per_s1"] = no / n1
    nk = s1.select("name_key").unique().with_columns(_x=pl.lit(True))
    sk = s1.filter(pl.col("street_core").is_not_null()).select("street_core", "block_state").unique().with_columns(
        _y=pl.lit(True))
    x = orph.join(nk, on="name_key", how="left").join(sk, on=["street_core", "block_state"], how="left")
    out["orphan_nk_in_s1"] = float(x["_x"].fill_null(False).mean())
    out["orphan_street_in_s1"] = float(x["_y"].fill_null(False).mean())
    out["orphan_hn_null"] = float(orph["house_number"].is_null().mean())
    return out


def stage_distract(tags: list[str]):
    with Run(f"distractors: orphan composition synthetic vs real universe (per-S1 +K equal / +1 token / other; "
             f"orphan name-key and street-key sharing) for {tags}") as r:
        res = {}
        for tag in tags:
            U = json.loads(RES.read_text(encoding="utf-8"))["build"][tag]["universe"]
            d = syn_dir(tag)
            cols = ["entity_id", "name_key", "street_core", "block_state"]
            s1 = pl.read_parquet(d / "norm_test_s1.parquet", columns=["entity_id", "house_number"]).hstack(
                pl.read_parquet(d / "v1" / "normx_test_s1.parquet", columns=cols).drop("entity_id"))
            meta = pl.read_parquet(d / "records_meta.parquet")
            orph_ids = meta.filter(~pl.col("kind").is_in(["match", "ghost"])).select("entity_id")
            so = pl.concat([pl.read_parquet(d / f"norm_test_{x}.parquet", columns=["entity_id", "house_number"]).hstack(
                pl.read_parquet(d / "v1" / f"normx_test_{x}.parquet", columns=cols).drop("entity_id"))
                for x in ("s2", "s3")]).join(orph_ids, on="entity_id", how="semi")
            syn = _orphan_profile(s1, so)
            if U == "FR":      # no labels: France real orphans are unknown
                res[tag] = {"synthetic": syn}
                for k in syn:
                    r.nums[f"{tag}:{k}"] = f"syn {syn[k]:.3f}"
                continue
            # real universe: same S1, the universe's orphan records (train norm cache + normx)
            ru = pl.read_parquet(CACHE / "train_record_universe.parquet", columns=["rec_id", f"status_{U}"]).filter(
                pl.col(f"status_{U}") == "orphan").select(pl.col("rec_id").alias("entity_id"))
            ro = pl.concat([pl.read_parquet(CACHE / f"norm_train_{x}.parquet", columns=["entity_id", "house_number"])
                            .hstack(pl.read_parquet(CACHE / "v1" / f"normx_train_{x}.parquet", columns=cols)
                                    .drop("entity_id")).join(ru, on="entity_id", how="semi") for x in ("s2", "s3")])
            real = _orphan_profile(s1, ro)
            res[tag] = {"synthetic": syn, "real": real}
            for k in real:
                r.nums[f"{tag}:{k}"] = f"real {real[k]:.3f} syn {syn.get(k, 0):.3f}"
            del s1, so, ro
            gc.collect()
        res_set(["distractors"], res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--universe", default="US_A")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tags", default="US_A_it1,IN_it1")
    ap.add_argument("--name", default="syn_it1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_q", type=int, default=200_000)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--overlay", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--with_real", action="store_true")
    a = ap.parse_args(argv)
    tags = a.tags.split(",")
    if a.stage == "build":
        stage_build(a.universe, a.tag or f"{a.universe}_it1", seed=a.seed, n_jobs=a.jobs, profile_overlay=a.overlay,
                    limit=a.limit)
    elif a.stage == "mirror":
        stage_mirror(tags)
    elif a.stage == "train":
        stage_train(tags, a.name, n_q=a.n_q, seed=a.seed, extra_real=a.with_real)
    elif a.stage == "eval":
        stage_eval(a.name, tags)
    elif a.stage == "psi":
        stage_psi(tags, a.name)
    elif a.stage == "distract":
        stage_distract(tags)
    elif a.stage == "pruner_syn":
        stage_pruner_syn(tags, a.name)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
