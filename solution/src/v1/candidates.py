"""v1 production candidate generation (phase A1).  Report: eda_outputs/04a_candidates.md, log: 04a_candidates.log.

Blocking is src/blocking.py DEFAULT_CONFIG, unchanged (M5 name+addr TF-IDF in-state top-25 + 10 empty-address,
M6 token IDF top-25, M4 address TF-IDF in-state top-10, M2 house number + street core + state, null-hub filter).
This module only makes it production-ready:

1. normx: the improved normalized frames, built ONCE for every train/test S1/S2/S3 row, in the norm-cache row order
   (`build_normx`).  improve_name_latin exactly as 03c / block_entities apply it: S2/S3 rows with a non-Latin
   name are re-normalized from the RAW name with the src/translit.py hook, India rows get translit's Latin
   canonicalization, S1 rows get no raw (all train and test S1 names are Latin); then add_keys.  Both steps are
   record-local, so building them once over all rows equals building them per universe.  The Indic
   out-of-vocabulary guard (translit.indic_oov_count on the RAW name) is stored next to the translit output.
2. candidates: generate_candidates per universe (train) / per country (test), queries = ALL S1 of the universe
   (every role) or country, pool = the universe pool (in_<U>) or the country's test pool.  Queries run in
   chunks; every statistic of the passes is fitted on the pool only, so chunking is exact, except the null-hub
   filter, which is therefore applied ONCE on the union of all chunks with n_queries = all queries (what one
   block_entities call would do).
3. train files carry y (1 iff (s1_id, rec_id) is a ground-truth pair) and fold.

CLI (run from the project root; set the thread env first or rely on the defaults below):
    python -m src.v1.candidates normx                 # 6 normx files (~10 min)
    python -m src.v1.candidates universe US_A         # US_A | US_B | IN  -> data_cache/v1/cand_<U>.parquet
    python -m src.v1.candidates test US               # US | India | France -> data_cache/v1/cand_test_<ctry>.parquet
    python -m src.v1.candidates check03c US_A         # reproduce 03c's val&sub0 candidates from normx
    python -m src.v1.candidates eval                  # full-fold-0 ceiling tables -> eda_outputs/04a_ceiling.csv
    python -m src.v1.candidates summary               # cost/profile table + missed val pairs -> eda_outputs/04a_*.csv

Python:
    from src.v1.candidates import run_universe, run_test_country, make_candidates, train_frames, test_frames
"""
from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

_THREADS = os.environ.get("V1_THREADS", "12")
for _v in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "BLOCKING_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import psutil  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import blocking as B  # noqa: E402

CACHE = ROOT / "data_cache"
V1 = CACHE / "v1"
OUT = ROOT / "eda_outputs"
LOG = OUT / "04a_candidates.log"
UNIVERSES = ("US_A", "US_B", "IN")
UNIVERSE_COUNTRY = {"US_A": "US", "US_B": "US", "IN": "India"}
# query chunk sizes (index refit per chunk ~60-90 s); halved automatically when a chunk's peak RSS > RAM_SOFT_GB
MAX_Q = {"US": 340_000, "India": 300_000}
MAX_Q_DEFAULT = 300_000
RAM_SOFT_GB = float(os.environ.get("V1_RAM_SOFT_GB", "15"))

NORMX_COLS = ["entity_id", "country", "name_latin", "name_key", "street_core", "name_skel", "block_state",
              "addr_text", "indic_oov", "name_latin_changed"]
BLOCK_NORM_COLS = ["entity_id", "country", "addr_tokens", "house_number"]      # from data_cache/norm_*
BLOCK_X_COLS = ["name_latin", "name_key", "addr_text", "block_state", "street_core"]  # from data_cache/v1/normx_*
METHODS = list(B.DEFAULT_CONFIG)
INDIC_CHARS = "[ऀ-ൿ]"


# ----------------------------------------------------------------------------------------------------------------
# logging / memory
# ----------------------------------------------------------------------------------------------------------------
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(start: str, what: str, numbers: str, outputs: str = "-") -> None:
    """One line per run: start | end | what | key numbers | outputs."""
    line = f"{start} | {now()} | {what} | {numbers} | {outputs}\n"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line)
    print("LOG:", line.strip(), flush=True)


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


def peak_wset_gb() -> float:
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 1e9  # Windows: process-lifetime peak working set


class MemSampler:
    """Samples this process's RSS every `every` s inside a with-block; .peak (GB), .dt (s)."""

    def __init__(self, every: float = 0.25):
        self.every, self.peak, self._stop = every, 0.0, threading.Event()

    def _run(self):
        p = psutil.Process()
        while not self._stop.is_set():
            self.peak = max(self.peak, p.memory_info().rss / 1e9)
            self._stop.wait(self.every)

    def __enter__(self):
        self.base = rss_gb()
        self.peak = self.base
        self.t0 = time.perf_counter()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._th.join()
        self.peak = max(self.peak, rss_gb())
        self.dt = time.perf_counter() - self.t0


# ----------------------------------------------------------------------------------------------------------------
# 1. improved normalized frames
# ----------------------------------------------------------------------------------------------------------------
def build_normx(split: str, src: str, chunk: int = 1_500_000) -> dict:
    """data_cache/v1/normx_<split>_<src>.parquet: every row of data_cache/norm_<split>_<src>, same order.
    name_latin = blocking.improve_name_latin output, + add_keys columns, + indic_oov (translit.indic_oov_count of the
    RAW name; 0 when the name has no Indic character) and name_latin_changed (vs the norm cache)."""
    from src import translit as T

    t0 = time.perf_counter()
    norm = pl.read_parquet(CACHE / f"norm_{split}_{src}.parquet",
                           columns=["entity_id", "country", "name_script", "name_latin", "addr_clean", "addr_tokens",
                                    "state_code"])
    raw_all = pl.read_parquet(CACHE / f"{split}_{src}.parquet",
                              columns=["entity_id", "business_name", "business_address", "country"])
    # Indic OOV guard on the raw name (mandatory companion of the translit dictionary)
    ind = raw_all.filter(pl.col("business_name").fill_null("").str.contains(INDIC_CHARS))
    oov = ind.select("entity_id", indic_oov=pl.Series([T.indic_oov_count(s) for s in ind["business_name"]],
                                                      dtype=pl.Int16))
    raw = None
    if src != "s1":  # 03c / block_entities: raw only for the pool side (all S1 names are Latin anyway)
        nonlatin = norm.filter(pl.col("name_script") != "latin")["entity_id"]
        raw = raw_all.filter(pl.col("entity_id").is_in(nonlatin.implode()))
        n_nonlatin = nonlatin.len()
    else:
        n_nonlatin = norm.filter(pl.col("name_script") != "latin").height
    del raw_all
    parts = []
    for s in range(0, norm.height, chunk):
        part = norm.slice(s, chunk).with_row_index("_ri", offset=s).with_columns(_nl0=pl.col("name_latin"))
        x = B.add_keys(B.improve_name_latin(part, raw)).sort("_ri")
        parts.append(x.with_columns(
            name_latin_changed=pl.col("name_latin").fill_null("") != pl.col("_nl0").fill_null(""))
            .drop("_ri", "_nl0"))
        del part, x
        gc.collect()
    x = pl.concat(parts)
    del parts
    x = x.join(oov, on="entity_id", how="left", maintain_order="left").with_columns(
        pl.col("indic_oov").fill_null(0).cast(pl.Int16))
    assert x["entity_id"].equals(norm["entity_id"]), "row order changed"
    x = x.select(NORMX_COLS)
    path = V1 / f"normx_{split}_{src}.parquet"
    x.write_parquet(path, compression="zstd")
    st = {"rows": x.height, "non_latin_names": int(n_nonlatin), "name_latin_changed": int(x["name_latin_changed"].sum()),
          "indic_oov_ge1": int((x["indic_oov"] >= 1).sum()), "sec": round(time.perf_counter() - t0, 1),
          "rss_gb": round(rss_gb(), 2)}
    return st


# ----------------------------------------------------------------------------------------------------------------
# 2. blocking frames
# ----------------------------------------------------------------------------------------------------------------
def _frame(split: str, src: str) -> pl.DataFrame:
    n = pl.read_parquet(CACHE / f"norm_{split}_{src}.parquet", columns=BLOCK_NORM_COLS)
    x = pl.read_parquet(V1 / f"normx_{split}_{src}.parquet", columns=["entity_id"] + BLOCK_X_COLS)
    assert n["entity_id"].equals(x["entity_id"]), f"normx_{split}_{src} out of sync with the norm cache"
    return n.hstack(x.drop("entity_id"))


def _index(df: pl.DataFrame, col: str) -> pl.DataFrame:
    return df.with_row_index(col).with_columns(pl.col(col).cast(pl.Int32))


def train_frames(u: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(queries, pool) for train universe u: queries = ALL S1 of u (every role) sorted by entity_id with int32 q;
    pool = S2 then S3 records with in_<u>, in norm-cache order (as 03c_common.load_universe), with int32 r."""
    sp = pl.read_parquet(OUT / "val_split_s1_ids.parquet", columns=["s1_id", "universe"])
    ids = sp.filter(pl.col("universe") == u)["s1_id"]
    q = _frame("train", "s1").filter(pl.col("entity_id").is_in(ids.implode())).sort("entity_id")
    ru = pl.read_parquet(CACHE / "train_record_universe.parquet", columns=["rec_id", f"in_{u}"])
    rids = ru.filter(pl.col(f"in_{u}"))["rec_id"]
    p = pl.concat([_frame("train", s).filter(pl.col("entity_id").is_in(rids.implode())) for s in ("s2", "s3")])
    return _index(q, "q"), _index(p, "r")


def test_frames(country: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(queries, pool) for one test country: all test S1 of the country, S2 then S3 records of the country."""
    q = _frame("test", "s1").filter(pl.col("country") == country).sort("entity_id")
    p = pl.concat([_frame("test", s).filter(pl.col("country") == country) for s in ("s2", "s3")])
    return _index(q, "q"), _index(p, "r")


# ----------------------------------------------------------------------------------------------------------------
# 3. chunked union + one global null-hub filter
# ----------------------------------------------------------------------------------------------------------------
def make_candidates(q: pl.DataFrame, p: pl.DataFrame, *, tag: str, max_q: int = MAX_Q_DEFAULT,
                    config: dict | None = None, null_hub_frac: float | None = 0.002,
                    ram_soft_gb: float = RAM_SOFT_GB) -> tuple[pl.DataFrame, dict]:
    """q / p: blocking frames with int32 q (0..nq-1) / r (0..np-1).  Returns (cand, stats); cand has q, r, methods,
    s_<method>, rk_<method> after the null-hub filter, sorted by (q, r)."""
    config = B.DEFAULT_CONFIG if config is None else config
    tmp = V1 / "tmp" / f"{tag}_{os.getpid()}"   # per process: a concurrent run can never delete these chunk files
    tmp.mkdir(parents=True, exist_ok=True)
    files, chunks, start, size, i = [], [], 0, max_q, 0
    while start < q.height:
        n = min(size, q.height - start)
        if 0 < q.height - start - n < size // 4:  # avoid a tiny last chunk (a refit costs ~1 min)
            n = q.height - start
        qc = q.slice(start, n)
        tim: dict = {}
        with MemSampler() as m:
            c = B.generate_candidates(qc, p, config, timings=tim, null_hub_frac=None)
        f = tmp / f"chunk{i:02d}.parquet"
        c.write_parquet(f)
        files.append(f)
        chunks.append({"chunk": i, "queries": n, "pairs": c.height, "sec": round(m.dt, 1),
                       "peak_rss_gb": round(m.peak, 2), "per_method_s": {k: round(v, 1) for k, v in tim.items()}})
        print(f"[{tag}] chunk {i}: {n:,} queries -> {c.height:,} pairs in {m.dt:.0f}s, peak rss {m.peak:.2f} GB",
              chunks[-1]["per_method_s"], flush=True)
        del c, qc
        gc.collect()
        start += n
        i += 1
        if m.peak > ram_soft_gb and size > 50_000:
            size = max(50_000, size // 2)
            print(f"[{tag}] peak {m.peak:.1f} GB > {ram_soft_gb} GB: next chunks {size:,} queries", flush=True)
    cand = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    n_raw = cand.height
    deg_raw = cand.group_by("r").len("d")["d"]
    cand = B.drop_null_hubs(cand, q.height, null_hub_frac).sort("q", "r")
    for f in files:
        f.unlink()
    try:
        tmp.rmdir()
    except OSError:
        pass
    stats = {"chunks": chunks, "pairs_before_hub_filter": n_raw, "pairs": cand.height,
             "hub_filter_dropped_pairs": n_raw - cand.height,
             "hub_threshold": max(20, (null_hub_frac or 0) * q.height) if null_hub_frac else None,
             "indegree_max_before_hub_filter": int(deg_raw.max()) if len(deg_raw) else 0}
    return cand, stats


def profile(cand: pl.DataFrame, q: pl.DataFrame, p: pl.DataFrame) -> dict:
    """Label-free candidate profile: per-S1 counts, per-method pairs per S1, record in-degree pathologies."""
    nq, npool = q.height, p.height
    per_q = np.zeros(nq, dtype=np.int64)
    cq = cand.group_by("q").len("n")
    per_q[cq["q"].to_numpy()] = cq["n"].to_numpy()
    deg = cand.group_by("r").len("d")
    d = deg["d"].to_numpy()
    out = {"n_queries": nq, "n_pool": npool, "pairs": cand.height,
           "cand_mean": float(per_q.mean()), "cand_p50": float(np.percentile(per_q, 50)),
           "cand_p95": float(np.percentile(per_q, 95)), "cand_p99": float(np.percentile(per_q, 99)),
           "cand_max": int(per_q.max()), "zero_cand_queries": int((per_q == 0).sum()),
           "per_method_pairs_per_s1": {m: round(cand.filter((pl.col("methods") & B.METHOD_BITS[m]) > 0).height / nq, 2)
                                       for m in METHODS},
           "recs_reached_share": deg.height / npool,
           "indeg_p50": float(np.percentile(d, 50)), "indeg_p95": float(np.percentile(d, 95)),
           "indeg_p99": float(np.percentile(d, 99)), "indeg_p999": float(np.percentile(d, 99.9)),
           "indeg_max": int(d.max())}
    for thr in (100, 200, 500, 1000):
        big = deg.filter(pl.col("d") > thr)
        out[f"recs_indeg_gt{thr}"] = big.height
        out[f"pairs_share_indeg_gt{thr}"] = float(big["d"].sum() / cand.height) if cand.height else 0.0
    top = (deg.sort("d", descending=True).head(8)
           .join(p.select("r", "entity_id", "name_latin", "addr_text"), on="r", how="left"))
    out["top_hubs"] = [{"rec_id": r["entity_id"], "indeg": int(r["d"]), "name_latin": r["name_latin"],
                        "addr_text": r["addr_text"]} for r in top.iter_rows(named=True)]
    return out


def _finish(cand: pl.DataFrame, q: pl.DataFrame, p: pl.DataFrame) -> pl.DataFrame:
    s_cols = [c for c in cand.columns if c.startswith("s_") or c.startswith("rk_")]
    order = []
    for m in METHODS:
        order += [c for c in (f"s_{m}", f"rk_{m}") if c in s_cols]
    return cand.with_columns(s1_id=q["entity_id"].gather(cand["q"]), rec_id=p["entity_id"].gather(cand["r"]),
                             methods=pl.col("methods").cast(pl.Int32)).select(
        "q", "r", "s1_id", "rec_id", "methods", *order)


def run_universe(u: str, max_q: int | None = None) -> Path:
    """Blocks ALL S1 of train universe u against the u pool; writes data_cache/v1/cand_<u>.parquet
    (s1_id, rec_id, fold, y, methods, s_*/rk_*) and eda_outputs/04a_stats_<u>.json."""
    st0, t0 = now(), time.perf_counter()
    q, p = train_frames(u)
    t_load = time.perf_counter() - t0
    print(f"[{u}] queries {q.height:,} pool {p.height:,} load {t_load:.0f}s rss {rss_gb():.2f} GB", flush=True)
    cand, st = make_candidates(q, p, tag=u, max_q=max_q or MAX_Q[UNIVERSE_COUNTRY[u]])
    t1 = time.perf_counter()
    prof = profile(cand, q, p)
    # labels: ground truth of the universe's S1, mapped to (q, r)
    gt = pl.read_parquet(CACHE / "train_gt_pairs.parquet", columns=["s1_id", "rec_id"])
    gq = (gt.join(q.select(pl.col("entity_id").alias("s1_id"), "q"), on="s1_id", how="inner"))
    gqr = gq.join(p.select(pl.col("entity_id").alias("rec_id"), "r"), on="rec_id", how="inner").select("q", "r")
    cand = (cand.join(gqr.with_columns(y=pl.lit(1, pl.Int8)), on=["q", "r"], how="left", maintain_order="left")
            .with_columns(pl.col("y").fill_null(0).cast(pl.Int8)))
    fold = pl.read_parquet(OUT / "val_split_s1_ids.parquet", columns=["s1_id", "fold"])
    qf = q.select("q", pl.col("entity_id").alias("s1_id")).join(fold, on="s1_id", how="left", maintain_order="left")
    fold_arr = qf.sort("q")["fold"].cast(pl.Int8)
    out = _finish(cand, q, p)
    out = out.with_columns(fold=fold_arr.gather(out["q"]), y=cand["y"]).select(
        "s1_id", "rec_id", "fold", "y", *[c for c in out.columns if c not in ("q", "r", "s1_id", "rec_id")])
    path = V1 / f"cand_{u}.parquet"
    out.write_parquet(path, compression="zstd")
    t_fin = time.perf_counter() - t1
    stats = {"universe": u, "load_s": round(t_load, 1), "union_s": round(sum(c["sec"] for c in st["chunks"]), 1),
             "finish_s": round(t_fin, 1), "total_s": round(time.perf_counter() - t0, 1),
             "peak_rss_gb": round(max(c["peak_rss_gb"] for c in st["chunks"]), 2),
             "peak_wset_gb": round(peak_wset_gb(), 2),
             "truth_pairs_universe_s1": gq.height, "truth_pairs_in_pool": gqr.height,
             "truth_pairs_in_candidates": int(out["y"].sum()), **st, "profile": prof}
    (OUT / f"04a_stats_{u}.json").write_text(json.dumps(stats, indent=1, default=str))
    log_line(st0, f"candidates universe {u} (all {q.height:,} S1 x {p.height:,} pool, {len(st['chunks'])} chunks)",
             f"pairs={out.height:,} ({prof['cand_mean']:.1f}/S1 p95 {prof['cand_p95']:.0f} max {prof['cand_max']}) "
             f"true pairs in cands {stats['truth_pairs_in_candidates']:,}/{gq.height:,} "
             f"hub-dropped {st['hub_filter_dropped_pairs']:,} union {stats['union_s']:.0f}s total "
             f"{stats['total_s']:.0f}s peak_rss {stats['peak_rss_gb']:.2f}GB (wset {stats['peak_wset_gb']:.2f})",
             f"{path.relative_to(ROOT).as_posix()}, eda_outputs/04a_stats_{u}.json")
    return path


TIE_RANK_COLS = ("rk_tfidf_name_addr", "rk_token_idf")


def key_digest(df: pl.DataFrame) -> str:
    """Row-order-sensitive digest of (s1_id, rec_id) (polars' seeded xxh3 is the same on every platform)."""
    import hashlib
    h = df.select(pl.concat_str(["s1_id", "rec_id"], separator="\x1f").hash(seed=7)).to_series().to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()


def apply_tie_ranks(out: pl.DataFrame, country: str) -> tuple[pl.DataFrame, dict]:
    """Make the two top-25 rank columns platform-independent.

    sparse_dot_topn(sort=True) orders EQUAL scores with the C++ library's std::sort: MSVC (Windows) keeps them in heap
    order, libstdc++ (Linux) may permute them.  The kept pairs and all scores are the same on every platform (same
    float32 arithmetic, same heap), so only rk_tfidf_name_addr / rk_token_idf can differ, and only inside groups of
    exactly tied scores (top-10 methods are unaffected: both libraries insertion-sort n <= 16).  The ranks of the
    reference run (the ones the models were trained and scored with) are shipped in artifacts/blocking_ties/; they are
    applied only after checking that the pair list is identical (digest) and that every rank that differs lies in a
    tie group of the same query.  Returns (frame, report)."""
    art = ROOT / "artifacts" / "blocking_ties" / f"rk_test_{country}.parquet"
    rep = {"country": country, "applied": False}
    if not art.exists() or os.environ.get("BER_TIE_RANKS", "1") == "0":
        return out, rep
    meta = json.loads(art.with_suffix(".json").read_text(encoding="utf-8"))
    t = pl.read_parquet(art)
    assert t.height == out.height == meta["rows"], (t.height, out.height, meta["rows"])
    assert key_digest(out) == meta["key_digest"], f"{country}: blocking pairs differ from the reference run"
    for col in TIE_RANK_COLS:
        a, b = out[col], t[col]
        assert (a.is_null() == b.is_null()).all(), f"{country} {col}: method membership differs from the reference"
        diff = (a != b).fill_null(False)
        n = int(diff.sum())
        if n:
            s = "s_" + col[3:]
            x = (out.select("s1_id", s, part=pl.col(col) >= 10_000).with_columns(d=diff)
                 .with_columns(n=pl.len().over("s1_id", "part", s)))
            assert int(x.filter(pl.col("d"))["n"].min()) >= 2, f"{country} {col}: a rank differs outside a tie group"
        rep[col + "_changed"] = n
    out = out.with_columns(t[c].alias(c) for c in TIE_RANK_COLS)
    rep["applied"] = True
    return out, rep


def run_test_country(country: str, max_q: int | None = None) -> Path:
    """Blocks all test S1 of `country` against the country's test pool; writes data_cache/v1/cand_test_<country>.parquet
    (s1_id, rec_id, methods, s_*/rk_*) and eda_outputs/04a_stats_test_<country>.json."""
    st0, t0 = now(), time.perf_counter()
    q, p = test_frames(country)
    t_load = time.perf_counter() - t0
    print(f"[test {country}] queries {q.height:,} pool {p.height:,} load {t_load:.0f}s rss {rss_gb():.2f} GB",
          flush=True)
    cand, st = make_candidates(q, p, tag=f"test_{country}", max_q=max_q or MAX_Q.get(country, MAX_Q_DEFAULT))
    t1 = time.perf_counter()
    prof = profile(cand, q, p)
    out = _finish(cand, q, p).drop("q", "r")
    out, tie = apply_tie_ranks(out, country)
    print(f"[test {country}] tie ranks: {tie}", flush=True)
    path = V1 / f"cand_test_{country}.parquet"
    out.write_parquet(path, compression="zstd")
    stats = {"country": country, "load_s": round(t_load, 1), "union_s": round(sum(c["sec"] for c in st["chunks"]), 1),
             "finish_s": round(time.perf_counter() - t1, 1), "total_s": round(time.perf_counter() - t0, 1),
             "peak_rss_gb": round(max(c["peak_rss_gb"] for c in st["chunks"]), 2),
             "peak_wset_gb": round(peak_wset_gb(), 2), **st, "profile": prof, "tie_ranks": tie}
    (OUT / f"04a_stats_test_{country}.json").write_text(json.dumps(stats, indent=1, default=str))
    log_line(st0, f"candidates test {country} ({q.height:,} S1 x {p.height:,} pool, {len(st['chunks'])} chunks)",
             f"pairs={out.height:,} ({prof['cand_mean']:.1f}/S1 p95 {prof['cand_p95']:.0f} max {prof['cand_max']}) "
             f"zero-cand S1 {prof['zero_cand_queries']} indeg max {prof['indeg_max']} >200: {prof['recs_indeg_gt200']} "
             f"hub-dropped {st['hub_filter_dropped_pairs']:,} union {stats['union_s']:.0f}s total "
             f"{stats['total_s']:.0f}s peak_rss {stats['peak_rss_gb']:.2f}GB (wset {stats['peak_wset_gb']:.2f})",
             f"{path.relative_to(ROOT).as_posix()}, eda_outputs/04a_stats_test_{country}.json")
    return path


def test_countries() -> list[str]:
    return sorted(pl.read_parquet(CACHE / "norm_test_s1.parquet", columns=["country"])["country"].unique().to_list())


# ----------------------------------------------------------------------------------------------------------------
# 4. checks and evaluation (exact scorer)
# ----------------------------------------------------------------------------------------------------------------
def check_03c(u: str) -> dict:
    """Re-run 03c's exact setting (val & sub==0 queries only, one call, hub filter on those queries) from normx and
    compare with eda_outputs/03c_work/final_<u>_DEFAULT.parquet; also compare the pre-hub-filter pairs of those
    queries with the production file (which differs only through the hub threshold)."""
    st0 = now()
    q_all, p = train_frames(u)
    sp = pl.read_parquet(OUT / "val_split_s1_ids.parquet").filter(
        (pl.col("universe") == u) & (pl.col("role") == "val") & (pl.col("sub") == 0))
    q = _index(q_all.filter(pl.col("entity_id").is_in(sp["s1_id"].implode())).drop("q").sort("entity_id"), "q")
    with MemSampler() as m:
        c = B.generate_candidates(q, p, B.DEFAULT_CONFIG, null_hub_frac=None)
    c_hub = B.drop_null_hubs(c, q.height, 0.002)
    ref = pl.read_parquet(OUT / "03c_work" / f"final_{u}_DEFAULT.parquet")
    key = ["q", "r"]
    both = c_hub.join(ref, on=key, how="inner", suffix="_ref")
    res = {"universe": u, "queries": q.height, "pairs_now": c_hub.height, "pairs_03c": ref.height,
           "pairs_both": both.height,
           "only_now": c_hub.join(ref, on=key, how="anti").height, "only_03c": ref.join(c_hub, on=key, how="anti").height,
           "methods_equal": float((both["methods"] == both["methods_ref"]).mean()),
           "s_name_addr_maxabsdiff": float((both["s_tfidf_name_addr"] - both["s_tfidf_name_addr_ref"]).abs().max()),
           "sec": round(m.dt, 1)}
    # production file restricted to these queries (hub threshold from all universe queries)
    prod = pl.read_parquet(V1 / f"cand_{u}.parquet", columns=["s1_id", "rec_id"]).join(
        sp.select("s1_id"), on="s1_id", how="semi")
    cc = c.with_columns(s1_id=q["entity_id"].gather(c["q"]), rec_id=p["entity_id"].gather(c["r"]))
    res["prod_pairs_sub0"] = prod.height
    res["prod_minus_prehub"] = prod.join(cc, on=["s1_id", "rec_id"], how="anti").height
    res["prehub_minus_prod"] = cc.join(prod, on=["s1_id", "rec_id"], how="anti").height
    print(res, flush=True)
    (OUT / f"04a_check03c_{u}.json").write_text(json.dumps(res, indent=1))
    log_line(st0, f"check03c {u} (val&sub0 {q.height:,} queries, one call, 03c setting)",
             f"pairs now {res['pairs_now']:,} vs 03c {res['pairs_03c']:,}; only_now {res['only_now']:,} only_03c "
             f"{res['only_03c']:,}; methods equal {res['methods_equal']:.6f}; production-vs-prehub extra "
             f"{res['prod_minus_prehub']:,} missing {res['prehub_minus_prod']:,}",
             f"eda_outputs/04a_check03c_{u}.json")
    return res


def _cand_stats(n_c: np.ndarray) -> dict:
    return {"cand_mean": float(n_c.mean()), "cand_p50": float(np.percentile(n_c, 50)),
            "cand_p95": float(np.percentile(n_c, 95)), "cand_p99": float(np.percentile(n_c, 99)),
            "cand_max": int(n_c.max())}


def _summ(pe: pl.DataFrame) -> dict:
    ns = pe.filter(pl.col("t") > 0)
    return {"n_ent": pe.height, "singleton_rate": float((pe["t"] == 0).mean()),
            "f05_ceiling": float(pe["f"].mean()), "entity_hit": float((ns["k"] > 0).mean()),
            "pair_recall": float(pe["k"].sum() / pe["t"].sum()), "lost_entities": int((ns["k"] == 0).sum()),
            **_cand_stats(pe["n_cand"].to_numpy())}


def evaluate() -> pl.DataFrame:
    """Exact-scorer ceiling (pred = candidates with y == 1) per universe / country / mix on val fold 0 (full),
    sub 0, sub {1,2,3}, and the train role; per-method stats on val fold 0.  Writes eda_outputs/04a_ceiling.csv,
    04a_methods_val.csv."""
    from src.scorer import per_entity_f05

    st0 = now()
    sp = pl.read_parquet(OUT / "val_split_s1_ids.parquet", columns=["s1_id", "universe", "fold", "sub", "role"])
    gt = pl.read_parquet(CACHE / "train_gt_pairs.parquet", columns=["s1_id", "rec_id"])
    subsets = {"val_full": pl.col("role") == "val",
               "val_sub0": (pl.col("role") == "val") & (pl.col("sub") == 0),
               "val_sub123": (pl.col("role") == "val") & (pl.col("sub") > 0),
               "val_sub01": (pl.col("role") == "val") & (pl.col("sub") <= 1),
               "val_sub23": (pl.col("role") == "val") & (pl.col("sub") >= 2),
               "train_folds1-4": pl.col("role") == "train"}
    pes = {k: [] for k in subsets}
    mrows = []
    for u in UNIVERSES:
        c = pl.read_parquet(V1 / f"cand_{u}.parquet", columns=["s1_id", "rec_id", "y", "methods"])
        su = sp.filter(pl.col("universe") == u)
        n_c = c.group_by("s1_id").len("n_cand")
        for name, f in subsets.items():
            ids = su.filter(f).select("s1_id")
            truth = gt.join(ids, on="s1_id", how="semi")
            pred = c.filter(pl.col("y") == 1).join(ids, on="s1_id", how="semi").select("s1_id", "rec_id")
            pe = (per_entity_f05(pred, truth, ids["s1_id"])
                  .join(n_c, on="s1_id", how="left").with_columns(pl.col("n_cand").fill_null(0),
                                                                  universe=pl.lit(u)))
            pes[name].append(pe)
        # per-method on val fold 0
        cv = c.join(su.filter(pl.col("role") == "val").select("s1_id"), on="s1_id", how="semi")
        n_val = su.filter(pl.col("role") == "val").height
        t_val = gt.join(su.filter(pl.col("role") == "val").select("s1_id"), on="s1_id", how="semi").height
        for mth in METHODS:
            bit = B.METHOD_BITS[mth]
            x = cv.filter((pl.col("methods") & bit) > 0)
            only = cv.filter(pl.col("methods") == bit)
            mrows.append({"universe": u, "method": mth, "pairs_per_s1": x.height / n_val,
                          "pair_recall_alone": float(x["y"].sum() / t_val),
                          "true_pairs_only_this_method": int(only["y"].sum()),
                          "precision_of_pairs": float(x["y"].mean())})
        del c, cv
        gc.collect()
    rows = []
    for name in subsets:
        allpe = pl.concat(pes[name])
        for u in UNIVERSES:
            rows.append({"subset": name, "level": "universe", "group": u,
                         **_summ(allpe.filter(pl.col("universe") == u))})
        us = _summ(allpe.filter(pl.col("universe").is_in(["US_A", "US_B"])))
        ind = _summ(allpe.filter(pl.col("universe") == "IN"))
        rows.append({"subset": name, "level": "country", "group": "US", **us})
        rows.append({"subset": name, "level": "country", "group": "India", **ind})
        rows.append({"subset": name, "level": "mix", "group": "0.45US+0.55IN",
                     **{k: 0.45 * us[k] + 0.55 * ind[k] for k in
                        ("f05_ceiling", "entity_hit", "pair_recall", "cand_mean")}})
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_csv(OUT / "04a_ceiling.csv")
    md = pl.DataFrame(mrows)
    md.write_csv(OUT / "04a_methods_val.csv")
    with pl.Config(tbl_rows=40, tbl_width_chars=250, float_precision=5, tbl_cols=20):
        print(df)
        print(md)
    v = df.filter((pl.col("subset") == "val_full"))
    g = {r["group"]: r for r in v.iter_rows(named=True)}
    log_line(st0, "eval ceiling (exact scorer, pred = candidates with y==1)",
             f"val_full ceiling mix {g['0.45US+0.55IN']['f05_ceiling']:.5f} US {g['US']['f05_ceiling']:.5f} "
             f"(US_A {g['US_A']['f05_ceiling']:.5f} US_B {g['US_B']['f05_ceiling']:.5f}) India "
             f"{g['India']['f05_ceiling']:.5f}; hit US {g['US']['entity_hit']:.5f} IN {g['India']['entity_hit']:.5f}; "
             f"pair recall US {g['US']['pair_recall']:.5f} IN {g['India']['pair_recall']:.5f}",
             "eda_outputs/04a_ceiling.csv, eda_outputs/04a_methods_val.csv")
    return df


def summary() -> pl.DataFrame:
    """Cost + label-free profile per universe / test country (from eda_outputs/04a_stats_*.json) -> 04a_profile.csv;
    val fold-0 missed true pairs by record type -> 04a_missed_val.csv."""
    st0 = now()
    rows = []
    for tag in [*UNIVERSES, *[f"test_{c}" for c in test_countries()]]:
        f = OUT / f"04a_stats_{tag}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        p = s["profile"]
        rows.append({"target": tag, "queries": p["n_queries"], "pool": p["n_pool"], "chunks": len(s["chunks"]),
                     "pairs": p["pairs"], "cand_mean": p["cand_mean"], "cand_p50": p["cand_p50"],
                     "cand_p95": p["cand_p95"], "cand_p99": p["cand_p99"], "cand_max": p["cand_max"],
                     "zero_cand": p["zero_cand_queries"],
                     **{f"ppq_{m}": v for m, v in p["per_method_pairs_per_s1"].items()},
                     "recs_reached": p["recs_reached_share"], "indeg_p50": p["indeg_p50"], "indeg_p99": p["indeg_p99"],
                     "indeg_p999": p["indeg_p999"], "indeg_max": p["indeg_max"],
                     "indeg_max_before_hub": s["indegree_max_before_hub_filter"],
                     "recs_indeg_gt200": p["recs_indeg_gt200"], "pairs_share_indeg_gt200": p["pairs_share_indeg_gt200"],
                     "recs_indeg_gt1000": p["recs_indeg_gt1000"],
                     "pairs_share_indeg_gt1000": p["pairs_share_indeg_gt1000"],
                     "hub_threshold": s["hub_threshold"], "hub_dropped_pairs": s["hub_filter_dropped_pairs"],
                     "load_s": s["load_s"], "union_s": s["union_s"], "total_s": s["total_s"],
                     "peak_rss_gb": s["peak_rss_gb"], "peak_wset_gb": s["peak_wset_gb"]})
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_csv(OUT / "04a_profile.csv")
    # missed true pairs on val fold 0, by record type
    sp = pl.read_parquet(OUT / "val_split_s1_ids.parquet", columns=["s1_id", "universe", "role"])
    gt = pl.read_parquet(CACHE / "train_gt_pairs.parquet", columns=["s1_id", "rec_id", "src"])
    recx = pl.concat([pl.read_parquet(V1 / f"normx_train_{s}.parquet",
                                      columns=["entity_id", "addr_text", "name_latin", "indic_oov"])
                      for s in ("s2", "s3")]).rename({"entity_id": "rec_id"})
    s1x = pl.read_parquet(V1 / "normx_train_s1.parquet", columns=["entity_id", "name_latin"]).rename(
        {"entity_id": "s1_id", "name_latin": "s1_name"})
    mrows = []
    for u in UNIVERSES:
        ids = sp.filter((pl.col("universe") == u) & (pl.col("role") == "val")).select("s1_id")
        truth = gt.join(ids, on="s1_id", how="semi")
        c = pl.read_parquet(V1 / f"cand_{u}.parquet", columns=["s1_id", "rec_id", "y"]).filter(pl.col("y") == 1)
        miss = (truth.join(c, on=["s1_id", "rec_id"], how="anti").join(recx, on="rec_id", how="left")
                .join(s1x, on="s1_id", how="left"))
        tr = truth.join(recx.select("rec_id", "addr_text"), on="rec_id", how="left")
        mrows.append({"universe": u, "true_pairs": truth.height, "missed": miss.height,
                      "missed_share_empty_addr": float((miss["addr_text"].fill_null("") == "").mean()),
                      "true_share_empty_addr": float((tr["addr_text"].fill_null("") == "").mean()),
                      "missed_same_name": float((miss["name_latin"] == miss["s1_name"]).mean()),
                      "missed_S2": float((miss["src"] == "S2").mean()),
                      "missed_indic_oov": int((miss["indic_oov"] > 0).sum())})
    md = pl.DataFrame(mrows)
    md.write_csv(OUT / "04a_missed_val.csv")
    # hub composition: records with in-degree > 500, which passes reach them, empty address or not
    null_only = (pl.col("methods") == B.METHOD_BITS["tfidf_name_addr"]) & (pl.col("rk_tfidf_name_addr") > 10_000)
    hrows = []
    for tag in [*UNIVERSES, *[f"test_{c}" for c in test_countries()]]:
        f = V1 / f"cand_{tag}.parquet"
        if not f.exists():
            continue
        c = pl.read_parquet(f, columns=["rec_id", "methods", "rk_tfidf_name_addr"])
        deg = c.group_by("rec_id").len("d")
        hubs = deg.filter(pl.col("d") > 500)
        hp = c.join(hubs, on="rec_id", how="semi")
        split = "train" if tag in UNIVERSES else "test"
        addr = pl.concat([pl.read_parquet(V1 / f"normx_{split}_{s}.parquet", columns=["entity_id", "addr_text",
                                                                                         "name_latin"])
                          for s in ("s2", "s3")]).rename({"entity_id": "rec_id"}).join(hubs, on="rec_id", how="semi")
        hh = hubs.join(addr, on="rec_id", how="left")
        ne = hh.filter(pl.col("addr_text").fill_null("") != "").sort("d", descending=True)
        hrows.append({"target": tag, "records": deg.height, "hubs_gt500": hubs.height,
                      "hub_pairs_share": hp.height / c.height,
                      "hubs_empty_addr_share": float((hh["addr_text"].fill_null("") == "").mean()) if hh.height else 0.0,
                      "hub_pairs_null_partition_only_share": float(hp.select(null_only.mean()).item()) if hp.height else 0.0,
                      "nonempty_addr_hubs": ne.height,
                      "top_nonempty_addr_hubs": "; ".join(f"{r['name_latin']} @ {r['addr_text']} ({r['d']})"
                                                          for r in ne.head(3).iter_rows(named=True))})
        del c, deg, hp, addr
        gc.collect()
    hd = pl.DataFrame(hrows)
    hd.write_csv(OUT / "04a_hubs.csv")
    with pl.Config(tbl_rows=20, tbl_width_chars=250, float_precision=4, tbl_cols=40, fmt_str_lengths=200):
        print(df)
        print(md)
        print(hd)
    log_line(st0, "summary (profile + missed pairs)", f"{df.height} targets; missed val pairs "
             + ", ".join(f"{r['universe']} {r['missed']:,}/{r['true_pairs']:,} (empty addr {r['missed_share_empty_addr']:.2f})"
                         for r in mrows), "eda_outputs/04a_profile.csv, eda_outputs/04a_missed_val.csv, eda_outputs/04a_hubs.csv")
    return df


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    if cmd == "normx":
        which = argv[1:] or [f"{sp}_{s}" for sp in ("train", "test") for s in ("s1", "s2", "s3")]
        for w in which:
            st0 = now()
            split, src = w.split("_")
            st = build_normx(split, src)
            log_line(st0, f"normx {split} {src} (improve_name_latin + add_keys + indic_oov)",
                     ", ".join(f"{k}={v:,}" if isinstance(v, int) else f"{k}={v}" for k, v in st.items()),
                     f"data_cache/v1/normx_{split}_{src}.parquet")
            gc.collect()
    elif cmd == "universe":
        for u in argv[1:] or UNIVERSES:
            run_universe(u)
            gc.collect()
    elif cmd == "test":
        for ctry in argv[1:] or test_countries():
            run_test_country(ctry)
            gc.collect()
    elif cmd == "check03c":
        for u in argv[1:] or UNIVERSES:
            check_03c(u)
    elif cmd == "eval":
        evaluate()
    elif cmd == "summary":
        summary()
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
