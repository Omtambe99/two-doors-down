"""BASELINE v1: v0's pipeline rebuilt on the v1 components (phase B integration).

  python -m src.baseline_v1 --mode val                       # all val stages below, in order
  python -m src.baseline_v1 --mode val --stages features,train_l1,train_l2,s2feats,train_s2,evaluate,checks,stress
  python -m src.baseline_v1 --mode test                      # predict_test,write_test,test_checks -> output_v1/
Report: eda_outputs/04d_v1_integration.md.  Run log: eda_outputs/04d_v1.log.  Numbers: eda_outputs/04d_results.json.
Work files: data_cache/v1/b/.  Threads: V1B_THREADS (default 14) for polars / rapidfuzz / sparse / LightGBM.

Pipeline (every query is resolved inside its own universe; train universes US_A / US_B / IN, one per test country):
  1. Candidates: A1's DEFAULT_CONFIG blocking for ALL S1 of the universe / country (data_cache/v1/cand_*.parquet).
  2. Context features over ALL candidate pairs of the universe (label-free, same code on val and test):
       blocking score bs = 0.5 cos_name + 0.5 cos_addr (= M5's score, re-computed for every pair with M5's own
       TF-IDF vectorizers on the improved name_latin / addr_text), rank / gap of the candidate inside its query,
       number of candidates, rank / gap of the query among all queries that retrieved the record, record
       in-degree relative to the universe mean, blocking method bits, M4/M6/M2 scores and ranks.
       These replace v0's TF-IDF-cosine context features (cos, acos, via_*, rank_q, cos_gap, rank_r, r_indeg,
       cos_gap_r). v0's name-key frequencies are kept.  No country feature.
  3. Pair features: v0's pair_features (on the norm-cache strings) + A2's kept groups a,b,c,d,e,h
     (src/v1/features.KEEP_V1; group a replaces v0's 7 name columns in L2).
  4. Stage 1: LightGBM (v0 params) on the SAME 400K training queries v0 used (100K US_A + 100K US_B + 200K IN,
     role train = folds 1-4), early stopping on 5% held-out training queries; 4-fold out-of-fold scores for the
     training queries by fold id (fold models trained on the other three folds, best_iter rounds).
  5. Stage 2 (A3): record-vs-record extension model on the OOF stage-1 scores (lr 0.04, early stopping on 10% held-out
     training queries, refit at 1.1x); candidates with stage-1 p < 0.001 are not rescored (kept at p * 1e-3).
  6. Two thresholds per country tuned on the full val fold 0 with the exact scorer (src/scorer.py via
     baseline_v0.tune_and_score); unlabeled countries (France) use the thresholds tuned on pooled US+India val.
Ablation ladder (full fold 0): L0 v0 | L1 A1 candidates + v0-equivalent features | L2 L1 + A2 features | L3 L2 + stage 2.
"""
from __future__ import annotations

import os

N_THREADS = int(os.environ.get("V1B_THREADS", "14"))
for _v in ("BV0_THREADS", "V1_THREADS", "S2_THREADS", "POLARS_MAX_THREADS", "OMP_NUM_THREADS", "BLOCKING_THREADS"):
    os.environ[_v] = str(N_THREADS)
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import psutil  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=DeprecationWarning)

import src.baseline_v0 as B0  # noqa: E402  (imported, never edited)
from src import blocking as BL  # noqa: E402
from src.scorer import breakdown, per_entity_f05  # noqa: E402
from src.split import load_split, truth_pairs  # noqa: E402
from src.v1 import features as XF  # noqa: E402
from src.v1 import stage2 as S2  # noqa: E402
from src.v1 import run_stage2 as RS  # noqa: E402

CACHE = ROOT / "data_cache"
V1 = CACHE / "v1"
OUT = ROOT / "eda_outputs"
SMOKE = os.environ.get("V1B_SMOKE", "0") == "1"
WORK = V1 / ("b_smoke" if SMOKE else "b")
WORK.mkdir(parents=True, exist_ok=True)
FEAT = V1 / "b" / "feat"   # feature parts (smoke runs read the real parts, restricted to ~2.5% of the queries)
LOG = OUT / "04d_v1.log"
RES = OUT / ("04d_results_smoke.json" if SMOKE else "04d_results.json")
OUTDIR = ROOT / ("output_v1_smoke" if SMOKE else "output_v1")
UNIVERSES = ("US_A", "US_B", "IN")
MIX = {"US": 0.45, "India": 0.55}
TRAIN_Q = 200_000          # training queries per country (v0: 100K US_A + 100K US_B + 200K IN, seed 0)
SMOKE_Q = 3_000            # smoke: val and train queries per universe
P_FLOOR = 0.001            # stage 2 rescores candidates with stage-1 p >= P_FLOOR (A3)
MAX_ROUNDS = 150 if SMOKE else 4000
CHUNK_Q = 120_000          # queries per feature chunk

# ---------------------------------------------------------------------------------------------------------------------
# feature lists
# ---------------------------------------------------------------------------------------------------------------------
V0_PAIR = ["name_ratio", "name_pratio", "name_tset", "name_tsort", "name_jw", "nkey_eq", "name_tok_jacc", "legal",
           "q_ntok", "r_ntok", "r_domain_handle", "r_nonlatin", "r_has_alt", "addr_tset", "addr_ratio", "addr_jacc",
           "addr_shared", "state", "city", "r_addr_empty", "hn", "num_jacc", "num_shared", "num_extra", "src_s3"]
FREQ = ["q_s1freq", "q_poolfreq", "r_s1freq", "r_poolfreq"]
# v0 context/cosine features -> blocking-score equivalents over ALL queries of the universe / country
CTX = ["cos_name", "cos_addr", "bs", "rank_q", "bs_gap_q", "cn_gap_q", "ca_gap_q", "q_ncand", "rank_r", "bs_gap_r",
       "r_indeg_rel", "m_addr_exact", "m_tfidf_addr", "m_tfidf_name_addr", "m_token_idf", "rk_na", "na_null", "s_tok",
       "rk_tok", "tok_rel", "s_ta", "rk_ta", "s_ae"]
L1_FEATS = V0_PAIR + FREQ + CTX
XKEEP = list(XF.KEEP_V1)
L2_FEATS = [XF.V0_NAME_TWINS.get(f, f) for f in L1_FEATS] + [f for f in XKEEP if f not in XF.V0_NAME_TWINS.values()]
L3_FEATS = L2_FEATS + S2.S2_FEATURES + S2.S2_FEATURES_NUM
REC_CTX = ["rank_r", "bs_gap_r", "r_indeg_rel"]   # record-side competition features (density-sensitive)
L2NR_FEATS = [f for f in L2_FEATS if f not in REC_CTX]
T1Q_SRC = ["addr_jacc", "addr_tset", "hn", "num_extra", "x_name_tset", "x_name_ratio"]
DIAG = ["hn", "hn_d", "hn_dK", "street_eq", "r_is_acr", "acr_match", "x_nkey_eq", "x_name_tset", "r_addr_empty",
        "addr_jacc"]
assert len(set(L2_FEATS)) == len(L2_FEATS) and len(set(L1_FEATS)) == len(L1_FEATS)


# ---------------------------------------------------------------------------------------------------------------------
# logging: one line per run in eda_outputs/04d_v1.log (start | end | duration | what | status | numbers | outputs | RSS)
# ---------------------------------------------------------------------------------------------------------------------
def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


class _Mem:
    """Process RSS sampler (0.5 s): global peak and peak since the last reset."""

    def __init__(self):
        self.peak = self.run_peak = 0.0
        self._th = None

    def start(self):
        if self._th is None:
            self._th = threading.Thread(target=self._loop, daemon=True)
            self._th.start()

    def _loop(self):
        p = psutil.Process()
        while True:
            r = p.memory_info().rss / 1e9
            self.peak, self.run_peak = max(self.peak, r), max(self.run_peak, r)
            time.sleep(0.5)

    def reset(self):
        self.run_peak = rss_gb()


MEM = _Mem()


def say(*a):
    print(f"[{now()} rss={rss_gb():.1f}G]", *a, flush=True)


class Run:
    """with Run('what') as r: ... r.nums[k] = v; r.outs.append(path)  -> one line in the run log."""

    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def __enter__(self):
        MEM.start()
        MEM.reset()
        self.start, self.t0 = now(), time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        self.sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        line = (f"{self.start} | {now()} | {self.sec:.0f}s | {'[smoke] ' if SMOKE else ''}{self.what} | {status} | "
                f"{nums} | out: {', '.join(self.outs) if self.outs else '-'} | peak_rss {MEM.run_peak:.1f}G\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status, f"{self.sec:.0f}s")
        timing = load_res().get("timings", {})
        timing[self.what[:80]] = dict(sec=round(self.sec, 1), peak_rss_gb=round(MEM.run_peak, 2), status=status)
        save_res({"timings": timing})
        return False


def load_res() -> dict:
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(upd: dict):
    r = load_res()
    r.update(upd)
    RES.write_text(json.dumps(r, indent=1, default=float))


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


# ---------------------------------------------------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------------------------------------------------
def _attach_normx(df: pl.DataFrame, split: str, srcs: tuple[str, ...]) -> pl.DataFrame:
    nx = pl.concat([pl.read_parquet(V1 / f"normx_{split}_{s}.parquet", columns=["entity_id", "name_latin", "addr_text"])
                    for s in srcs]).rename({"name_latin": "nx_name", "addr_text": "nx_addr"})
    out = df.join(nx, on="entity_id", how="left", maintain_order="left")
    assert out.height == df.height and out["entity_id"].equals(df["entity_id"]), "normx join changed rows"
    return out


def frames_train(U: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """v0 frames (norm-cache columns + v0 keys) of ALL S1 of universe U (q) and its pool (r), + normx strings."""
    s1, pool = B0.load_train_universe((U,))
    return _attach_normx(s1, "train", ("s1",)), _attach_normx(pool, "train", ("s2", "s3"))


def frames_test(country: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    s1, pool = B0.load_test_country(country)
    return _attach_normx(s1, "test", ("s1",)), _attach_normx(pool, "test", ("s2", "s3"))


def load_recs(split: str, rec_ids: pl.Series | None = None) -> pl.DataFrame:
    """Record strings for stage-2 record-vs-record comparisons (improved name_latin from normx, norm address)."""
    frames = []
    for s in ("s2", "s3"):
        n = pl.read_parquet(CACHE / f"norm_{split}_{s}.parquet",
                            columns=["entity_id", "addr_clean", "addr_tokens", "house_number", "legal_form",
                                     "addr_numbers"])
        x = pl.read_parquet(V1 / f"normx_{split}_{s}.parquet", columns=["entity_id", "name_latin"])
        assert n["entity_id"].equals(x["entity_id"])
        f = n.hstack(x.drop("entity_id")).rename({"entity_id": "rec_id"}).with_columns(src=pl.lit(s.upper()))
        if rec_ids is not None:
            f = f.join(rec_ids.unique().to_frame("rec_id"), on="rec_id", how="semi")
        frames.append(f)
    return pl.concat(frames).select(S2.REC_COLS).with_columns(
        pl.col("name_latin", "addr_clean", "addr_tokens", "house_number", "legal_form", "addr_numbers").fill_null(""))


# ---------------------------------------------------------------------------------------------------------------------
# context features over ALL candidate pairs of a universe / country
# ---------------------------------------------------------------------------------------------------------------------
def build_context(cand: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame, info: dict | None = None) -> pl.DataFrame:
    """cand: A1 candidate rows (s1_id, rec_id, methods, s_*, rk_* [, fold, y]) of ALL queries of the universe/country.
    Returns q, r [, fold, y] + CTX + FREQ (string ids dropped; recover them with s1/pool entity_id.gather)."""
    t0 = time.time()
    keep = [c for c in ("fold", "y") if c in cand.columns]
    c = (cand.join(s1.select(pl.col("entity_id").alias("s1_id"), pl.col("q").cast(pl.Int32)), on="s1_id", how="left")
         .join(pool.select(pl.col("entity_id").alias("rec_id"), pl.col("r").cast(pl.Int32)), on="rec_id", how="left")
         .drop("s1_id", "rec_id"))
    assert c["q"].null_count() == 0 and c["r"].null_count() == 0, "candidate ids outside the frames"
    c = c.sort("q", "r")
    qi, ri = c["q"].to_numpy().astype(np.int64), c["r"].to_numpy().astype(np.int64)
    cos = {}
    for name, col in (("cos_name", "nx_name"), ("cos_addr", "nx_addr")):
        idx = BL.SparseIndex(analyzer="char_wb", weighting="tfidf").fit(pool[col])  # M5's vectorizer (no max_df)
        Q = idx.transform(s1[col])
        cos[name] = B0.rowdot(Q, idx.P, qi, ri)
        del idx, Q
        gc.collect()
    del qi, ri
    c = c.with_columns(cos_name=pl.Series(cos["cos_name"]), cos_addr=pl.Series(cos["cos_addr"]))
    del cos
    c = c.with_columns(bs=(0.5 * pl.col("cos_name") + 0.5 * pl.col("cos_addr")).cast(pl.Float32))
    # sanity: bs must equal M5's score wherever M5 produced the pair
    d = c.filter(pl.col("s_tfidf_name_addr").is_not_null()).select(
        (pl.col("bs") - pl.col("s_tfidf_name_addr")).abs().alias("d"))["d"]
    if info is not None:
        info["bs_vs_M5_maxabs"] = float(d.max()) if len(d) else 0.0
        info["bs_vs_M5_p999"] = float(d.quantile(0.999)) if len(d) else 0.0
    del d
    mean_indeg = c.height / pool.height
    f32 = pl.Float32
    c = c.with_columns(
        rank_q=pl.col("bs").rank("min", descending=True).over("q").cast(pl.Int16),
        bs_gap_q=(pl.col("bs").max().over("q") - pl.col("bs")).cast(f32),
        cn_gap_q=(pl.col("cos_name").max().over("q") - pl.col("cos_name")).cast(f32),
        ca_gap_q=(pl.col("cos_addr").max().over("q") - pl.col("cos_addr")).cast(f32),
        q_ncand=pl.len().over("q").cast(pl.Int16),
        rank_r=pl.col("bs").rank("min", descending=True).over("r").cast(pl.Int32),
        bs_gap_r=(pl.col("bs").max().over("r") - pl.col("bs")).cast(f32),
        r_indeg_rel=(pl.len().over("r") / mean_indeg).cast(f32),
        tok_rel=(pl.col("s_token_idf") / pl.col("s_token_idf").max().over("q")).cast(f32),
        m_addr_exact=((pl.col("methods") & BL.METHOD_BITS["addr_exact"]) > 0).cast(pl.Int8),
        m_tfidf_addr=((pl.col("methods") & BL.METHOD_BITS["tfidf_addr"]) > 0).cast(pl.Int8),
        m_tfidf_name_addr=((pl.col("methods") & BL.METHOD_BITS["tfidf_name_addr"]) > 0).cast(pl.Int8),
        m_token_idf=((pl.col("methods") & BL.METHOD_BITS["token_idf"]) > 0).cast(pl.Int8),
        na_null=(pl.col("rk_tfidf_name_addr") > 10_000).fill_null(False).cast(pl.Int8),
    ).rename({"rk_tfidf_name_addr": "rk_na", "s_token_idf": "s_tok", "rk_token_idf": "rk_tok", "s_tfidf_addr": "s_ta",
              "rk_tfidf_addr": "rk_ta", "s_addr_exact": "s_ae"}).drop("s_tfidf_name_addr", "methods")
    # v0 name-key frequencies (label-free counts over the whole universe S1 / pool)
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
    if info is not None:
        info.update(pairs_all=c.height, mean_indeg=round(mean_indeg, 3), context_s=round(time.time() - t0, 1))
    return c.select("q", "r", *keep, *CTX, *FREQ)


def query_chunks(c: pl.DataFrame, chunk_q: int):
    """Yield row slices of c (sorted by q) holding chunk_q queries each."""
    qv = c["q"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qv[1:] != qv[:-1]])
    for i in range(0, len(starts), chunk_q):
        lo = starts[i]
        hi = starts[i + chunk_q] if i + chunk_q < len(starts) else len(qv)
        yield c.slice(int(lo), int(hi - lo))


def featurize(cc: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame, xs1: pl.DataFrame, xpool: pl.DataFrame):
    """cc: context rows (q, r, ...) -> s1_id, rec_id + cc columns + v0 pair features + A2 kept features."""
    ids = pl.DataFrame({"s1_id": s1["entity_id"].gather(cc["q"]), "rec_id": pool["entity_id"].gather(cc["r"])})
    v0 = B0.pair_features(cc.select("q", "r"), s1, pool, float("nan")).drop("ctry_code")
    xf = XF.extra_pair_features(ids, xs1, xpool).select(XKEEP)
    return pl.concat([ids, cc.drop("q", "r"), v0.select(V0_PAIR), xf], how="horizontal")


def select_queries(U: str, spl: pl.DataFrame) -> pl.DataFrame:
    """val (fold 0) queries + v0's training sample (100K per US universe, 200K IN; seed 0 on sorted train ids)."""
    su = spl.filter(pl.col("universe") == U)
    n_tr = TRAIN_Q // (1 if U == "IN" else 2)
    tr = su.filter(pl.col("role") == "train").select("s1_id").sort("s1_id").sample(n_tr, seed=0)
    va = su.filter(pl.col("role") == "val").select("s1_id").sort("s1_id")
    if SMOKE:
        tr, va = tr.head(SMOKE_Q), va.sample(SMOKE_Q, seed=0)
    return pl.concat([va, tr])


# ---------------------------------------------------------------------------------------------------------------------
# val stage 1: features
# ---------------------------------------------------------------------------------------------------------------------
def stage_features(universes=UNIVERSES):
    spl = load_split()
    for U in universes:
        d = FEAT / U
        if (d / "_DONE").exists():
            say(f"features {U}: done already")
            continue
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("part_*.parquet"):
            f.unlink()
        with Run(f"features {U}: A1 candidates of ALL S1 -> context over all pairs -> v0 pair + A2 features for "
                 f"val + training-sample queries") as r:
            s1, pool = frames_train(U)
            cand = pl.read_parquet(V1 / f"cand_{U}.parquet")
            info = {}
            c = build_context(cand, s1, pool, info)
            del cand
            gc.collect()
            sel = select_queries(U, spl)
            selq = (s1.select(pl.col("q").cast(pl.Int32), pl.col("entity_id").alias("s1_id"))
                    .join(sel, on="s1_id", how="semi").select("q"))
            c = c.join(selq, on="q", how="semi").sort("q", "r")
            say(f"{U}: context done {info}; selected {selq.height:,} queries, {c.height:,} pairs")
            # sanity: identical training sample to v0's (ids in data_cache/03d/feat_{U})
            if not SMOKE:
                v0ids = pl.read_parquet(B0.WORK / f"feat_{U}.parquet", columns=["s1_id"]).unique()
                info["same_queries_as_v0"] = bool(v0ids.height == sel.height and
                                                  v0ids.join(sel, on="s1_id", how="anti").height == 0)
            t1 = time.time()
            xs1, xpool = XF.prepare(*XF.load_universe_frames(U))
            info["a2_prepare_s"] = round(time.time() - t1, 1)
            t1 = time.time()
            n = 0
            for i, cc in enumerate(query_chunks(c, CHUNK_Q)):
                f = featurize(cc, s1, pool, xs1, xpool)
                f.write_parquet(d / f"part_{i:02d}.parquet", compression="zstd")
                n += f.height
                say(f"{U} part {i}: {f.height:,} rows")
                del f
                gc.collect()
            info["feature_s"] = round(time.time() - t1, 1)
            info["rows_written"] = n
            info["val_pairs_true"] = int(c.filter(pl.col("fold") == 0)["y"].sum())
            (d / "_DONE").write_text(json.dumps(info))
            r.nums.update(**info)
            r.outs.append(rel(d) + "/part_*.parquet")
            fs = load_res().get("features", {})
            fs[U] = info
            save_res({"features": fs})
            del c, s1, pool, xs1, xpool
            gc.collect()


def smoke_keep() -> pl.Expr:
    return (pl.col("s1_id").hash(seed=11) % 40) == 0


def scan_feat(U: str, role: str) -> pl.LazyFrame:
    files = sorted(str(f) for f in (FEAT / U).glob("part_*.parquet"))
    assert files, f"no feature parts for {U}"
    flt = (pl.col("fold") == 0) if role == "val" else (pl.col("fold") > 0)
    if SMOKE:
        flt = flt & smoke_keep()
    return pl.scan_parquet(files).filter(flt)


def load_rows(role: str, cols: list[str], universes=UNIVERSES) -> pl.DataFrame:
    """Feature rows of val (fold 0) or train (folds 1-4) queries + split meta (universe, country, sub, t)."""
    meta = load_split().select("s1_id", "universe", "country", "sub", "t")
    cols = list(dict.fromkeys(cols))
    out = []
    for U in universes:
        out.append(scan_feat(U, role).select(cols).collect())
    df = pl.concat(out, how="vertical_relaxed")
    return df.join(meta, on="s1_id", how="left", maintain_order="left")


def to_matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    X = np.empty((df.height, len(cols)), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = df[c].cast(pl.Float32).fill_null(np.nan).to_numpy()
    return X


def load_matrix(role: str, feats: list[str]) -> tuple[np.ndarray, pl.DataFrame]:
    """Float32 matrix of feats for role rows, filled universe by universe into a preallocated array (low peak RAM),
    + keys (s1_id, rec_id, y, fold, universe, country) in the same row order."""
    n = {U: scan_feat(U, role).select(pl.len()).collect().item() for U in UNIVERSES}
    X = np.empty((sum(n.values()), len(feats)), np.float32)
    keys, o = [], 0
    meta = load_split().select("s1_id", "universe", "country")
    for U in UNIVERSES:
        df = scan_feat(U, role).select(list(dict.fromkeys(["s1_id", "rec_id", "y", "fold"] + feats))).collect()
        assert df.height == n[U]
        for j, c in enumerate(feats):
            X[o:o + df.height, j] = df[c].cast(pl.Float32).fill_null(np.nan).to_numpy()
        keys.append(df.select("s1_id", "rec_id", "y", "fold"))
        o += df.height
        del df
        gc.collect()
    keys = pl.concat(keys).join(meta, on="s1_id", how="left", maintain_order="left")
    return X, keys


def predict_np(m, X: np.ndarray, chunk: int = 2_000_000) -> np.ndarray:
    return np.concatenate([m.predict(X[i:i + chunk], num_threads=N_THREADS) for i in range(0, X.shape[0], chunk)]) \
        if X.shape[0] else np.zeros(0)


def lgb_params(**kw) -> dict:
    return dict(B0.LGB_PARAMS, num_threads=N_THREADS, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# val stage 2: stage-1 models (L1, L2 [+ OOF])
# ---------------------------------------------------------------------------------------------------------------------
def fit_stage1(level: str, feats: list[str], oof: bool):
    import lightgbm as lgb
    params = lgb_params()
    with Run(f"stage-1 {level}: LightGBM v0 params on training queries (folds 1-4), {len(feats)} features, early stop "
             f"on 5% held-out training queries" + (" + 4 OOF fold models" if oof else "")) as r:
        X, keys = load_matrix("train", feats)
        y = keys["y"].to_numpy().astype(np.float32)
        fold = keys["fold"].to_numpy()
        hold = keys.select("s1_id").unique().sort("s1_id").sample(fraction=0.05, seed=0)
        ho = keys["s1_id"].is_in(hold["s1_id"].implode()).to_numpy()
        r.nums.update(rows=X.shape[0], queries=keys["s1_id"].n_unique(), pos_rate=float(y.mean()),
                      holdout_rows=int(ho.sum()))
        say(f"{level}: X {X.shape}, {X.nbytes / 1e9:.1f} GB")
        full = lgb.Dataset(X, y, feature_name=feats, free_raw_data=False, params=params).construct()
        dtr = full.subset(np.flatnonzero(~ho).astype(np.int32))
        dho = full.subset(np.flatnonzero(ho).astype(np.int32))
        t1 = time.time()
        m = lgb.train(params, dtr, MAX_ROUNDS, valid_sets=[dho],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        best = m.best_iteration or MAX_ROUNDS
        path = WORK / f"s1_{level}_full.txt"
        m.save_model(str(path))
        r.nums.update(best_iter=best, train_s=round(time.time() - t1), holdout_logloss=float(
            m.best_score["valid_0"]["binary_logloss"]))
        r.outs.append(rel(path))
        imp = pl.DataFrame({"feature": feats, "gain": m.feature_importance("gain", iteration=best)}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        imp.write_csv(OUT / f"04d_importance_{level}.csv")
        r.outs.append(f"eda_outputs/04d_importance_{level}.csv")
        del dtr, dho
        gc.collect()
        if oof:
            p = np.full(X.shape[0], np.nan, np.float32)
            aucs = {}
            from sklearn.metrics import roc_auc_score
            for k in (1, 2, 3, 4):
                t1 = time.time()
                dk = full.subset(np.flatnonzero(fold != k).astype(np.int32))
                mk = lgb.train(params, dk, best)
                mk.save_model(str(WORK / f"s1_{level}_fold{k}.txt"))
                te = fold == k
                p[te] = predict_np(mk, X[te])
                aucs[k] = float(roc_auc_score(y[te], p[te]))
                say(f"{level} fold {k}: {time.time() - t1:.0f}s auc {aucs[k]:.5f}")
                del dk, mk
                gc.collect()
            assert not np.isnan(p).any()
            keys.with_columns(p=pl.Series(p)).write_parquet(WORK / f"oof_{level}.parquet")
            r.nums.update(**{f"oof_auc_f{k}": v for k, v in aucs.items()})
            r.outs += [rel(WORK / f"s1_{level}_fold{k}.txt") for k in (1, 2, 3, 4)] + [rel(WORK / f"oof_{level}.parquet")]
        del full, X, y, keys
        gc.collect()
        info = load_res().get("stage1", {})
        info[level] = dict(r.nums)
        save_res({"stage1": info})
    predict_val(level, feats, m)
    return m


def predict_val(level: str, feats: list[str], m=None):
    import lightgbm as lgb
    if m is None:
        m = lgb.Booster(model_file=str(WORK / f"s1_{level}_full.txt"))
    with Run(f"stage-1 {level}: predict val fold 0 (full model)") as r:
        outs = []
        for U in UNIVERSES:
            va = load_rows("val", ["s1_id", "rec_id", "y"] + feats, universes=(U,))
            p = predict_np(m, to_matrix(va, feats))
            outs.append(va.select("s1_id", "rec_id", "y", "universe", "country", "sub", "t").with_columns(
                p=pl.Series(p)))
            del va
            gc.collect()
        vp = pl.concat(outs)
        path = WORK / f"valpred_{level}.parquet"
        vp.write_parquet(path)
        r.nums.update(rows=vp.height, entities=vp["s1_id"].n_unique())
        r.outs.append(rel(path))


# ---------------------------------------------------------------------------------------------------------------------
# val stage 3: stage 2 (A3) on L2
# ---------------------------------------------------------------------------------------------------------------------
def s2_input(df: pl.DataFrame) -> pl.DataFrame:
    """A3's query-level t1q_* / d_* features read name_tset / name_ratio: use the improved-name twins (L2)."""
    return df.with_columns(name_tset=pl.col("x_name_tset"), name_ratio=pl.col("x_name_ratio"))


def _rows_for(keys: pl.DataFrame, cols: list[str], role: str) -> pl.DataFrame:
    """Feature rows (cols) of the (s1_id, rec_id) pairs in keys, + keys' other columns."""
    cols = list(dict.fromkeys(["s1_id", "rec_id"] + cols))
    out = []
    for U in UNIVERSES:
        k = keys.filter(pl.col("universe") == U)
        x = scan_feat(U, role).select(cols).join(k.select("s1_id", "rec_id").lazy(), on=["s1_id", "rec_id"],
                                                  how="semi").collect()
        out.append(k.join(x, on=["s1_id", "rec_id"], how="left"))
        del x
        gc.collect()
    return pl.concat(out, how="vertical_relaxed")


def stage_s2feats():
    for tag, src, role in (("train", "oof_L2.parquet", "train"), ("val", "valpred_L2.parquet", "val")):
        with Run(f"stage-2 features [{tag}]: stage-1 L2 p ({'OOF' if tag == 'train' else 'full model'}) >= "
                 f"{P_FLOOR}, record-vs-record comparisons on normx names") as r:
            k = pl.read_parquet(WORK / src)
            n0, pos0 = k.height, int(k["y"].sum())
            k = k.filter(pl.col("p") >= P_FLOOR).select([c for c in ("s1_id", "rec_id", "y", "universe", "country",
                                                                     "sub", "fold", "p") if c in k.columns])
            x = _rows_for(k, L2_FEATS + T1Q_SRC, role)
            recs = load_recs("train", x["rec_id"])
            f = S2.s2_features(s2_input(x), recs)
            del x, recs
            gc.collect()
            path = WORK / f"s2_{tag}.parquet"
            f.write_parquet(path)
            r.nums.update(rows_in=n0, rows_rescored=f.height, queries=f["s1_id"].n_unique(), pos_in=pos0,
                          pos_rescored=int(f["y"].sum()))
            r.outs.append(rel(path))
            del f
            gc.collect()


def stage_train_s2():
    import lightgbm as lgb
    with Run(f"stage-2 train: {len(L3_FEATS)} features (L2 + A3 stage-2), lr 0.04, early stop on 10% held-out "
             f"training queries, refit on all at 1.1x best_iter") as r:
        tr = pl.read_parquet(WORK / "s2_train.parquet")
        m, best = RS.train_s2(tr, L3_FEATS, params={"learning_rate": 0.04, "num_threads": N_THREADS},
                              max_rounds=MAX_ROUNDS)
        path = WORK / "s2_model.txt"
        m.save_model(str(path))
        r.nums.update(rows=tr.height, pos=int(tr["y"].sum()), best_iter=best, trees=m.num_trees())
        r.outs.append(rel(path))
        imp = pl.DataFrame({"feature": L3_FEATS, "gain": m.feature_importance("gain")}).with_columns(
            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        imp.write_csv(OUT / "04d_importance_L3.csv")
        del tr
        gc.collect()
    with Run("stage-2 predict val fold 0") as r:
        va = pl.read_parquet(WORK / "s2_val.parquet")
        p2 = predict_np(m, to_matrix(va, L3_FEATS))
        path = WORK / "s2pred_val.parquet"
        va.select("s1_id", "rec_id", "y", "universe", "country", "sub", p1="p").with_columns(
            p2=pl.Series(p2)).write_parquet(path)
        r.nums.update(rows=va.height)
        r.outs.append(rel(path))
    _ = lgb


def l3_scores(vp1: pl.DataFrame, s2: pl.DataFrame) -> pl.DataFrame:
    """Final score per candidate: stage-2 p2 on rescored rows, stage-1 p * 1e-3 (< every grid threshold) elsewhere."""
    rest = vp1.join(s2.select("s1_id", "rec_id"), on=["s1_id", "rec_id"], how="anti").with_columns(
        p=pl.col("p") * 1e-3)
    return pl.concat([s2.select("s1_id", "rec_id", "y", pl.col("p2").alias("p")),
                      rest.select("s1_id", "rec_id", "y", "p")])


# ---------------------------------------------------------------------------------------------------------------------
# val stage 4: evaluation (exact scorer)
# ---------------------------------------------------------------------------------------------------------------------
def val_ents(sub=None) -> pl.DataFrame:
    e = B0.eval_ents(sub)
    if SMOKE:
        e = e.filter(smoke_keep())
    return e


def level_pairs(level: str) -> pl.DataFrame:
    if level == "L0":
        return pl.read_parquet(B0.WORK / "valpred.parquet", columns=["s1_id", "rec_id", "y", "p"])
    if level in ("L1", "L2", "L2nr"):
        return pl.read_parquet(WORK / f"valpred_{level}.parquet", columns=["s1_id", "rec_id", "y", "p"])
    vp = pl.read_parquet(WORK / "valpred_L2.parquet", columns=["s1_id", "rec_id", "y", "p"])
    return l3_scores(vp, pl.read_parquet(WORK / "s2pred_val.parquet"))


LEVEL_NAMES = {"L0": "v0 (submitted; v0 blocking + 42 features incl. ctry_code)",
               "L1": "A1 candidates + v0-equivalent features (no ctry_code)",
               "L2": "L1 + A2 features (K3_abcdeh)", "L3": "L2 + A3 stage-2 extension model",
               "L2nr": "ablation: L2 without record-side context (rank_r, bs_gap_r, r_indeg_rel)"}


def stage_evaluate(levels=("L0", "L1", "L2", "L3")):
    e = val_ents()
    truth = truth_pairs(e.select("s1_id"))
    results = load_res().get("ladder", {})
    bds, ets, ans = [], [], []
    for lv in levels:
        if lv == "L0" and SMOKE:
            continue
        with Run(f"evaluate {lv} [{LEVEL_NAMES[lv]}]: two-tau per country on full fold 0 (exact scorer) + held-out half")\
                as r:
            pairs = level_pairs(lv).join(e.select("s1_id"), on="s1_id", how="semi")
            out = RS.full_eval(pairs, lv, truth, e, detail=True)
            out["heldout"] = RS.heldout_half(pairs, truth, lv)
            # candidate ceiling (perfect matcher on this candidate set)
            pe_c = per_entity_f05(pairs.filter(pl.col("y") == 1), truth, e.select("s1_id")).join(
                e.select("s1_id", "universe", "country"), on="s1_id")
            ceil = {c: float(pe_c.filter(pl.col("country") == c)["f"].mean()) for c in MIX}
            out["ceiling"] = dict(ceil, mix=sum(MIX[c] * ceil[c] for c in MIX))
            out["cands_per_entity"] = pairs.height / e.height
            bds.append(out.pop("breakdown"))
            ets.append(out.pop("error_types"))
            ans.append(out.pop("anatomy"))
            results[lv] = out
            r.nums.update(mix=out["mix"], US=out["US"], India=out["India"], US_A=out["US_A"], US_B=out["US_B"],
                          tau_US=str(out["tau_US"]), tau_India=str(out["tau_India"]),
                          pooled=str((out["pooled"]["tau1"], out["pooled"]["tau2"])),
                          heldout_applied_sub23=out["heldout"]["applied_sub23"]["mix"],
                          heldout_retuned_sub23=out["heldout"]["retuned_sub23"]["mix"], ceiling_mix=out["ceiling"]["mix"])
            del pairs
            gc.collect()
        save_res({"ladder": results})
    if bds:
        sfx = ("_smoke" if SMOKE else "") + ("" if tuple(levels) == ("L0", "L1", "L2", "L3") else "_" + "_".join(levels))
        pl.concat(bds, how="diagonal_relaxed").write_csv(OUT / f"04d_breakdown{sfx}.csv")
        pl.concat(ets, how="diagonal_relaxed").write_csv(OUT / f"04d_error_types{sfx}.csv")
        pl.concat(ans, how="diagonal_relaxed").write_csv(OUT / f"04d_ext_anatomy{sfx}.csv")


def final_policy() -> dict:
    lad = load_res()["ladder"]["L3"]
    return {"US": tuple(lad["tau_US"]), "India": tuple(lad["tau_India"]),
            "pooled": (lad["pooled"]["tau1"], lad["pooled"]["tau2"])}


# ---------------------------------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------------------------------
def _decoy_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("decoy03", OUT / "03_decoy_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def profile(scores: pl.DataFrame, pred: pl.DataFrame, n_ent: int) -> dict:
    """Label-free prediction profile. scores: s1_id, p (final score of every candidate); pred: s1_id, rec_id."""
    top = scores.group_by("s1_id").agg(pl.col("p").max().alias("top"))
    per = pred.group_by("s1_id").len("k")
    claim = pred.group_by("rec_id").len("n")
    return {"n_entities": n_ent, "share_empty": 1 - per.height / n_ent, "preds_per_entity": pred.height / n_ent,
            "share_ge6_preds": float((per["k"] >= 6).sum() / n_ent),
            "top1_ge_0.9": float((top["top"] >= 0.9).sum() / n_ent),
            "top1_in_0.3_0.9": float(((top["top"] >= 0.3) & (top["top"] < 0.9)).sum() / n_ent),
            "records_claimed_by_2plus_s1": float((claim["n"] >= 2).mean()) if claim.height else 0.0}


def diag_rates(pred_diag: pl.DataFrame) -> dict:
    """France 5.4-style shares over predicted pairs (needs DIAG columns)."""
    n = pred_diag.height
    if n == 0:
        return {}
    acr = pred_diag.filter(pl.col("r_is_acr") == 1)
    return {"pred_pairs": n,
            "pred_plusK_offset_pct": 100 * float((pred_diag["hn_dK"] == 1).mean()),
            "pred_plusK_same_street_pct": 100 * float(((pred_diag["hn_dK"] == 1) & (pred_diag["street_eq"] == 1)).mean()),
            "pred_acronym_pct": 100 * float((pred_diag["r_is_acr"] == 1).mean()),
            "pred_acronym_initials_match_pct_of_acronyms": 100 * float((acr["acr_match"] == 1).mean()) if acr.height
            else None,
            "pred_neither_namekey_nor_hn_pct": 100 * float(((pred_diag["x_nkey_eq"] != 1) & (pred_diag["hn"] != 1))
                                                           .mean()),
            "pred_name_tset_lt50_pct": 100 * float((pred_diag["x_name_tset"] < 50).mean()),
            "pred_empty_addr_pct": 100 * float((pred_diag["r_addr_empty"] == 1).mean())}


def stage_checks():
    e = val_ents()
    truth = truth_pairs(e.select("s1_id"))
    pol = final_policy()
    res = {}
    with Run("checks on val: decoy acceptance (03_decoy_check logic) L3 vs v0, val prediction profiles + "
             "France-style diagnostics") as r:
        l3 = level_pairs("L3").join(e.select("s1_id", "country", "universe"), on="s1_id")
        l0 = level_pairs("L0").join(e.select("s1_id", "country", "universe"), on="s1_id") if not SMOKE else None
        preds = {}
        v0pol = {"US": (0.72, 0.73), "India": (0.68, 0.72)}
        for lv, pairs, pp in (("L3", l3, pol), ("L0", l0, v0pol)):
            if pairs is None:
                continue
            preds[lv] = pl.concat([B0.apply_policy(pairs.filter(pl.col("country") == c), *pp[c]) for c in MIX])
        # decoys: same-name, same-street-word, +K house number (03_decoy_check.decoys) among val S1
        D = _decoy_module()
        tr1 = D.keyed(CACHE / "norm_train_s1.parquet")
        trp = pl.concat([D.keyed(CACHE / "norm_train_s2.parquet"), D.keyed(CACHE / "norm_train_s3.parquet")])
        spl = load_split()
        from src.split import record_universe
        ru = record_universe().select("rec_id", "owner_s1", "in_US_A", "in_US_B", "in_IN")
        dec = []
        for U in UNIVERSES:
            s1u = tr1.join(e.filter(pl.col("universe") == U).select(pl.col("s1_id").alias("entity_id")),
                           on="entity_id", how="semi")
            pu = trp.join(ru.filter(pl.col(f"in_{U}")).select(pl.col("rec_id").alias("entity_id")), on="entity_id",
                          how="semi")
            dec.append(D.decoys(s1u, pu))
        dec = (pl.concat(dec).join(ru.select("rec_id", "owner_s1"), on="rec_id", how="left")
               .with_columns(true=(pl.col("owner_s1") == pl.col("s1_id")).fill_null(False))
               .join(e.select("s1_id", "country"), on="s1_id"))
        _ = spl
        dres = {}
        for lv, pr in preds.items():
            z = dec.join(pr.with_columns(pred=pl.lit(True)), on=["s1_id", "rec_id"], how="left").with_columns(
                pl.col("pred").fill_null(False))
            cand = level_pairs(lv).select("s1_id", "rec_id").with_columns(cand=pl.lit(True))
            z = z.join(cand, on=["s1_id", "rec_id"], how="left").with_columns(pl.col("cand").fill_null(False))
            for c in MIX:
                zc = z.filter(pl.col("country") == c)
                neg = zc.filter(~pl.col("true"))
                hard = neg.filter(pl.col("d").is_in(D.K_HARD))
                dres[f"{lv}_{c}"] = {"neg_decoys": neg.height, "neg_in_candidates": float(neg["cand"].mean()),
                                     "neg_predicted_rate": float(neg["pred"].mean()),
                                     "hard_neg_predicted_rate": float(hard["pred"].mean()) if hard.height else None,
                                     "true_plusK_predicted_rate": float(zc.filter(pl.col("true"))["pred"].mean())}
                r.nums[f"{lv}_{c}_neg_decoy_pred"] = dres[f"{lv}_{c}"]["neg_predicted_rate"]
        res["decoys_val"] = dres
        ref = json.loads((OUT / "03_decoy_check.json").read_text())["v0_on_val_decoys"]
        res["decoys_v0_reference_03"] = {c: ref[c]["neg_decoys_predicted_rate"] for c in MIX}
        # val profiles + diagnostics per country (L3)
        va = _rows_for(preds["L3"].join(e.select("s1_id", "universe"), on="s1_id"), DIAG, "val").drop("universe")
        prof = {}
        for c in MIX:
            ec = e.filter(pl.col("country") == c)
            sc = l3.filter(pl.col("country") == c)
            pr = preds["L3"].join(ec.select("s1_id"), on="s1_id", how="semi")
            prof[c] = profile(sc, pr, ec.height)
            prof[c].update(diag_rates(pr.join(va, on=["s1_id", "rec_id"], how="left")))
            for U in (("US_A", "US_B") if c == "US" else ("IN",)):
                eu = ec.filter(pl.col("universe") == U)
                pru = pr.join(eu.select("s1_id"), on="s1_id", how="semi")
                prof[U] = profile(sc.join(eu.select("s1_id"), on="s1_id", how="semi"), pru, eu.height)
                prof[U].update(diag_rates(pru.join(va, on=["s1_id", "rec_id"], how="left")))
        res["val_profiles"] = prof
        save_res({"checks": res})
        r.outs.append("eda_outputs/04d_results.json[checks]")


# ---------------------------------------------------------------------------------------------------------------------
# chunked scoring (test countries and the density stress test)
# ---------------------------------------------------------------------------------------------------------------------
def score_pairs(c: pl.DataFrame, s1, pool, xs1, xpool, recs, m1, m2, chunk_q=100_000, keep_y=False) -> pl.DataFrame:
    """c: context rows (q, r, ... [y]) of every candidate -> s1_id, rec_id, p1 (stage 1 L2), p2 (stage 2, null when
    p1 < P_FLOOR), p (final score) + DIAG columns."""
    outs = []
    for i, cc in enumerate(query_chunks(c, chunk_q)):
        t0 = time.time()
        F = featurize(cc, s1, pool, xs1, xpool)
        F = F.with_columns(p=pl.Series(predict_np(m1, to_matrix(F, L2_FEATS)), dtype=pl.Float64))
        x = s2_input(F.filter(pl.col("p") >= P_FLOOR))
        f2 = S2.s2_features(x, recs)
        del x
        f2 = f2.select("s1_id", "rec_id", p2=pl.Series(predict_np(m2, to_matrix(f2, L3_FEATS))))
        o = (F.select("s1_id", "rec_id", *(["y"] if keep_y else []), pl.col("p").alias("p1"), *DIAG)
             .join(f2, on=["s1_id", "rec_id"], how="left", maintain_order="left")
             .with_columns(p=pl.when(pl.col("p2").is_not_null()).then(pl.col("p2")).otherwise(pl.col("p1") * 1e-3)))
        outs.append(o)
        say(f"  scored chunk {i}: {F.height:,} pairs ({f2.height:,} rescored) {time.time() - t0:.0f}s")
        del F, f2, o
        gc.collect()
    return pl.concat(outs)


def _models():
    import lightgbm as lgb
    return (lgb.Booster(model_file=str(WORK / "s1_L2_full.txt")), lgb.Booster(model_file=str(WORK / "s2_model.txt")))


def test_countries() -> list[str]:
    return sorted(pl.read_parquet(CACHE / "test_s1.parquet", columns=["country"])["country"].unique().to_list())


def stage_predict_test(countries=None):
    m1, m2 = _models()
    for ctry in countries or test_countries():
        path = WORK / f"pred_test_{ctry}.parquet"
        if path.exists():
            say(f"test {ctry}: done already")
            continue
        with Run(f"test {ctry}: context over all candidates -> features -> stage-1 L2 -> stage-2 -> scores") as r:
            s1, pool = frames_test(ctry)
            info = {}
            cand = pl.read_parquet(V1 / f"cand_test_{ctry}.parquet")
            c = build_context(cand, s1, pool, info)
            del cand
            gc.collect()
            xs1, xpool = XF.prepare(*XF.load_test_frames(ctry))
            recs = load_recs("test", pool["entity_id"])
            n_chunk = 60_000
            if SMOKE:
                c = c.filter(pl.col("q") < 20_000)
            out = score_pairs(c, s1, pool, xs1, xpool, recs, m1, m2, chunk_q=n_chunk)
            out.write_parquet(path)
            info.update(pairs=out.height, queries=out["s1_id"].n_unique(), rescored=int(out["p2"].is_not_null().sum()))
            r.nums.update(**info)
            r.outs.append(rel(path))
            ti = load_res().get("test_info", {})
            ti[ctry] = info
            save_res({"test_info": ti})
            del c, s1, pool, xs1, xpool, recs, out
            gc.collect()


def stage_write_test():
    pol = final_policy()
    with Run("write output_v1 (matching_results.tsv, candidate_pairs.tsv) + validate_submission.py --check-ids") as r:
        preds, cands, profs = [], [], {}
        for ctry in test_countries():
            pr = pl.read_parquet(WORK / f"pred_test_{ctry}.parquet")
            t = pol.get(ctry, pol["pooled"])
            pred = B0.apply_policy(pr.select("s1_id", "rec_id", "p"), *t)
            n_ent = pl.read_parquet(CACHE / "test_s1.parquet", columns=["country"]).filter(
                pl.col("country") == ctry).height
            profs[ctry] = dict(profile(pr.select("s1_id", "p"), pred, n_ent), tau1=t[0], tau2=t[1],
                               cands_per_entity=pr.height / n_ent)
            profs[ctry].update(diag_rates(pred.join(pr, on=["s1_id", "rec_id"], how="left")))
            preds.append(pred)
            cands.append(pr.select("s1_id", "rec_id"))
            r.nums[f"{ctry}_tau"] = str(t)
            del pr
        pred, cand = pl.concat(preds), pl.concat(cands)
        s1_all = pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "row_idx"]).sort("row_idx")
        OUTDIR.mkdir(exist_ok=True)

        def _write(pairs, col, path):
            g = pairs.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(",").alias(col))
            df = (s1_all.select(pl.col("entity_id").alias("source1_entity_id"))
                  .join(g.rename({"s1_id": "source1_entity_id"}), on="source1_entity_id", how="left",
                        maintain_order="left").with_columns(pl.col(col).fill_null("")))
            df.write_csv(path, separator="\t", quote_style="never")
            return df

        mdf = _write(pred, "matched_entity_ids", OUTDIR / "matching_results.tsv")
        _write(cand, "candidate_entity_ids", OUTDIR / "candidate_pairs.tsv")
        assert pred.join(cand, on=["s1_id", "rec_id"], how="anti").height == 0, "a match outside the candidates"
        r.nums.update(rows=mdf.height, pred_pairs=pred.height, cand_pairs=cand.height)
        r.outs += [rel(OUTDIR / "matching_results.tsv"), rel(OUTDIR / "candidate_pairs.tsv")]
        save_res({"test_profiles": profs})
    with Run("validate_submission.py --check-ids on output_v1") as r:
        from src.datapath import student_resource
        sr = student_resource()
        cmd = [sys.executable, str(sr / "utils" / "validate_submission.py"), "--matching",
               str(OUTDIR / "matching_results.tsv"), "--candidate", str(OUTDIR / "candidate_pairs.tsv"), "--test-dir",
               str(sr / "dataset" / "test"), "--check-ids"]
        pr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        txt = (pr.stdout + "\n" + pr.stderr).strip()
        (OUT / "04d_validate_submission.out").write_text(txt, encoding="utf-8")
        say(txt[-3000:])
        r.nums.update(returncode=pr.returncode, verdict=("PASS" if "PASS — no blocking issues" in txt and pr.returncode == 0
                                                         else "CHECK OUTPUT"))
        r.outs.append("eda_outputs/04d_validate_submission.out")
        save_res({"validator": dict(returncode=pr.returncode, tail=txt[-2000:])})


# ---------------------------------------------------------------------------------------------------------------------
# India density stress test (val sub0 queries re-blocked against IN pool + 21% of test-India records)
# ---------------------------------------------------------------------------------------------------------------------
def stage_stress():
    """India density stress (eda_outputs/03_india_density_stress.py, re-done for v1 blocking): ALL 883K IN S1 are
    re-blocked (A1 DEFAULT_CONFIG, A1 chunking, hub filter over all queries) against the IN pool + the same random 21%
    of test-India S2/S3 records (unlabeled, certainly not matches of any train S1) -> test-India records per S1 and
    unowned share.  Context over all queries, then the val (fold 0) IN queries are scored with the final model and
    the val-tuned India thresholds.  Natural reference = L3 on the same entities (same model, natural pool)."""
    from src.v1 import candidates as C
    m1, m2 = _models()
    pol = final_policy()
    e = val_ents().filter(pl.col("country") == "India")
    truth = truth_pairs(e.select("s1_id"))
    path = WORK / "stress_augmented.parquet"
    res = load_res().get("stress", {})
    if not path.exists():
        with Run("density stress: ALL IN S1 re-blocked against IN pool + 21% of test-India records (A1 blocking), "
                 "context over all queries, val IN queries scored with the final model") as r:
            q_all, p_nat = C.train_frames("IN")
            _, p_te = C.test_frames("India")
            n_add = int(round(4717565 / 809986 * q_all.height)) - p_nat.height
            rng = np.random.default_rng(20260925)
            add_ids = p_te.filter(pl.Series(rng.random(p_te.height) < n_add / p_te.height)).select("entity_id")
            add_ids.write_parquet(WORK / "stress_added_ids.parquet")
            p_aug = C._index(pl.concat([p_nat.drop("r"), p_te.join(add_ids, on="entity_id", how="semi").drop("r")]),
                             "r")
            info = dict(n_s1=q_all.height, pool_natural=p_nat.height, added=add_ids.height, pool_aug=p_aug.height,
                        records_per_s1=p_aug.height / q_all.height)
            say("stress", info)
            del p_nat, p_te
            gc.collect()
            if SMOKE:
                q_all = C._index(q_all.drop("q").sort("entity_id").head(30_000), "q")
            t1 = time.time()
            cand, st = C.make_candidates(q_all, p_aug, tag="b_stress_IN", max_q=C.MAX_Q["India"])
            info.update(blocking_s=round(time.time() - t1), hub_threshold=st["hub_threshold"],
                        hub_dropped=st["hub_filter_dropped_pairs"], pairs_all=cand.height)
            cand = cand.with_columns(s1_id=q_all["entity_id"].gather(cand["q"]),
                                     rec_id=p_aug["entity_id"].gather(cand["r"])).drop("q", "r")
            del q_all, p_aug
            gc.collect()
            cand = cand.join(truth.select("s1_id", "rec_id").with_columns(y=pl.lit(1, pl.Int8)),
                             on=["s1_id", "rec_id"], how="left").with_columns(pl.col("y").fill_null(0).cast(pl.Int8))
            # v0 frames of all IN S1 + augmented pool, context over ALL queries
            s1, pool = frames_train("IN")
            _, tpool = frames_test("India")
            tpool = tpool.join(add_ids, on="entity_id", how="semi")
            cols = [c for c in pool.columns if c != "r"]
            pool = pl.concat([pool.select(cols), tpool.select(cols)]).with_row_index("r")
            del tpool
            c = build_context(cand, s1, pool, info)
            del cand
            gc.collect()
            valq = (s1.select(pl.col("q").cast(pl.Int32), pl.col("entity_id").alias("s1_id"))
                    .join(e.select("s1_id"), on="s1_id", how="semi").select("q"))
            c = c.join(valq, on="q", how="semi").sort("q", "r")
            xs1, xpool = XF.load_universe_frames("IN")
            _, xtp = XF.load_test_frames("India")
            xpool = pl.concat([xpool, xtp.join(add_ids, on="entity_id", how="semi").select(xpool.columns)])
            del xtp
            xs1, xpool = XF.prepare(xs1, xpool)
            recs = pl.concat([load_recs("train", pool["entity_id"]), load_recs("test", add_ids["entity_id"])])
            out = score_pairs(c, s1, pool, xs1, xpool, recs, m1, m2, chunk_q=60_000, keep_y=True)
            out.write_parquet(path)
            info.update(val_queries=valq.height, val_pairs=out.height, val_cands_per_query=out.height / valq.height,
                        val_pairs_to_added_records=int(out["rec_id"].is_in(add_ids["entity_id"].implode()).sum()))
            r.nums.update(**info)
            r.outs.append(rel(path))
            res["run"] = info
            save_res({"stress": res})
            del c, s1, pool, xs1, xpool, recs, out
            gc.collect()
    pr = pl.read_parquet(path)
    nat = level_pairs("L3").join(e.select("s1_id"), on="s1_id", how="semi")
    for arm, sc in (("natural", nat), ("augmented", pr.select("s1_id", "rec_id", "y", "p"))):
        for sub, ee in (("full", e), ("sub0", e.filter(pl.col("sub") == 0))):
            scs = sc.join(ee.select("s1_id"), on="s1_id", how="semi")
            f_fixed, pe = B0.exact_score(scs, ee, truth, *pol["India"])
            bp = B0.best_policies(B0.grid_f(B0.entity_arrays(scs, ee)))
            f_opt, _ = B0.exact_score(scs, ee, truth, bp["tau1"], bp["tau2"])
            ceil = float(per_entity_f05(scs.filter(pl.col("y") == 1), truth, ee.select("s1_id"))["f"].mean())
            res[f"{arm}_{sub}"] = dict(
                f_fixed=f_fixed, f_retuned=f_opt, retuned=(bp["tau1"], bp["tau2"]), ceiling=ceil,
                cands_per_entity=scs.height / ee.height,
                profile=profile(scs.select("s1_id", "p"), B0.apply_policy(scs, *pol["India"]), ee.height),
                breakdown=breakdown(pe).drop("group").to_dicts()[0])
    res["delta_fixed_full"] = res["augmented_full"]["f_fixed"] - res["natural_full"]["f_fixed"]
    res["delta_fixed_sub0"] = res["augmented_sub0"]["f_fixed"] - res["natural_sub0"]["f_fixed"]
    res["thresholds"] = pol["India"]
    save_res({"stress": res})
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{now()} | {now()} | 0s | {'[smoke] ' if SMOKE else ''}density stress summary (IN val, val-tuned "
                f"thresholds {pol['India']}) | OK | natural {res['natural_full']['f_fixed']:.4f} augmented "
                f"{res['augmented_full']['f_fixed']:.4f} delta {res['delta_fixed_full']:+.4f} (re-tuned augmented "
                f"{res['augmented_full']['f_retuned']:.4f}); sub0 delta {res['delta_fixed_sub0']:+.4f}; ceiling "
                f"{res['natural_full']['ceiling']:.4f} -> {res['augmented_full']['ceiling']:.4f} | out: "
                f"eda_outputs/04d_results.json[stress] | -" + chr(10))


# ---------------------------------------------------------------------------------------------------------------------
# test checks (France sanity + test vs val profiles are written by write_test; decoys on test)
# ---------------------------------------------------------------------------------------------------------------------
def stage_test_checks():
    pol = final_policy()
    with Run("test checks: +K same-name same-street decoys among test predictions (03_decoy_check.decoys)") as r:
        D = _decoy_module()
        te1 = D.keyed(CACHE / "norm_test_s1.parquet")
        tep = pl.concat([D.keyed(CACHE / "norm_test_s2.parquet"), D.keyed(CACHE / "norm_test_s3.parquet")])
        out = {}
        for ctry in test_countries():
            pr = pl.read_parquet(WORK / f"pred_test_{ctry}.parquet", columns=["s1_id", "rec_id", "p"])
            pred = B0.apply_policy(pr, *pol.get(ctry, pol["pooled"]))
            s1c = te1.filter(pl.col("country") == ctry)
            dec = D.decoys(s1c, tep.filter(pl.col("country") == ctry))
            z = dec.join(pred.with_columns(pred=pl.lit(True)), on=["s1_id", "rec_id"], how="left").with_columns(
                pl.col("pred").fill_null(False))
            hard = z.filter(pl.col("d").is_in(D.K_HARD))
            out[ctry] = {"plusK_pairs_per_s1": dec.height / s1c.height,
                         "plusK_predicted_rate": float(z["pred"].mean()) if z.height else None,
                         "hard_plusK_predicted_rate": float(hard["pred"].mean()) if hard.height else None,
                         "hard_plusK_predicted_per_1000_s1": 1000 * int(hard["pred"].sum()) / s1c.height}
            r.nums[f"{ctry}_hard_pred_rate"] = out[ctry]["hard_plusK_predicted_rate"]
        save_res({"test_decoys": out})


VAL_STAGES = {"features": stage_features, "train_l1": lambda: fit_stage1("L1", L1_FEATS, oof=False),
              "train_l2": lambda: fit_stage1("L2", L2_FEATS, oof=True), "s2feats": stage_s2feats,
              "train_s2": stage_train_s2, "evaluate": stage_evaluate,
              "train_l2nr": lambda: fit_stage1("L2nr", L2NR_FEATS, oof=False),
              "evaluate_l2nr": lambda: stage_evaluate(("L2nr",)), "checks": stage_checks, "stress": stage_stress,
              "predict_l1": lambda: predict_val("L1", L1_FEATS), "predict_l2": lambda: predict_val("L2", L2_FEATS)}
TEST_STAGES = {"predict_test": stage_predict_test, "write_test": stage_write_test, "test_checks": stage_test_checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], required=True)
    ap.add_argument("--stages", default=None)
    ap.add_argument("--universes", default=None, help="features stage only: comma list")
    ap.add_argument("--countries", default=None, help="predict_test only: comma list")
    a = ap.parse_args()
    MEM.start()
    table = VAL_STAGES if a.mode == "val" else TEST_STAGES
    default = ("features,train_l1,train_l2,s2feats,train_s2,evaluate,checks,stress" if a.mode == "val"
               else "predict_test,write_test,test_checks")
    for st in (a.stages or default).split(","):
        if st == "features" and a.universes:
            stage_features(tuple(a.universes.split(",")))
        elif st == "predict_test" and a.countries:
            stage_predict_test(a.countries.split(","))
        else:
            table[st]()
    say(f"process peak RSS {MEM.peak:.1f} GB")


if __name__ == "__main__":
    main()
