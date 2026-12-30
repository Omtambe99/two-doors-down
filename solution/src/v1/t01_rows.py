"""Candidate-recall proxy test (eda_outputs/13_recall_t01.md), step 1: kept-pair rows at operating point t01.

t01 = pruner keep rule top-1 always + pp >= 0.01, cap 10 (src/v1/pruner.keep_expr(0.01, 10)); t03 = the production
rule (pp >= 0.03).  The t01 kept set = the t03 kept set + the EXTRA pairs with keep_expr(0.01) & ~keep_expr(0.03).

  python -m src.v1.t01_rows train_rows [US_A,US_B,IN]   # data_cache/t01/op_t01full/train_rows_<U>.parquet (t03full rows
                                                        # + featurized extras of ALL training queries, OOF pruner) and
                                                        # data_cache/t01/extra_pairs_train.parquet
  python -m src.v1.t01_rows val                         # data_cache/t01/extra_pairs_val.parquet (fold 0, full pruner)
  python -m src.v1.t01_rows test                        # data_cache/t01/extra_pairs_test.parquet (test union, full pruner)

train_rows: the production path of baseline_v12full.stage_train_rows (build_context over the full union -> cheap flags
-> OOF pruner fold model k for fold k -> rank -> keep rule -> featurize), restricted to the extra pairs.  Gates: (a) the
recomputed t03 kept set equals data_cache/v1/p/op_t03full/train_rows_<U> pair for pair; (b) for v1's 400K cached
training queries the recomputed extra rows are bit-identical to data_cache/v1/p/rows_<U>.parquet (which holds every
pair kept at the loosest op t003); as in stage_train_rows the cached rows are then used for those queries.
val: the fold-0 extras come straight from rows_<U>.parquet (full pruner pp, same as op t01's val rows).
test: pp / rk_pp of every test union pair with pp >= 0.003 (+ every t03-kept pair) were computed by the hand-off
data_cache/TRANSFERSAHIL5 (test_pp.py = baseline_v11.stage_predict_test's context + pruner_full path on the cached
test blocking); the t03 rule on them must reproduce output_v11/candidate_pairs.tsv exactly (checked here), then the
t01 extras are keep_expr(0.01) & ~keep_expr(0.03) (a pair with pp < 0.003 can never satisfy pp >= 0.01, so the
subset is sufficient).
Nothing is fit here.  Threads: T01_THREADS (default 8).  Log: eda_outputs/13_recall_t01.log.
"""
from __future__ import annotations

import os

N_THREADS = int(os.environ.get("T01_THREADS", "8"))
for _v in ("T01_THREADS", "V11_THREADS", "V1B_THREADS", "V1_THREADS", "S2_THREADS", "BV0_THREADS",
           "POLARS_MAX_THREADS", "OMP_NUM_THREADS", "BLOCKING_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "RAYON_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.baseline_v1 as V  # noqa: E402
import src.baseline_v11 as V11  # noqa: E402
from src.split import load_split  # noqa: E402
from src.v1 import features as XF  # noqa: E402
from src.v1 import pruner as PR  # noqa: E402

K = ["s1_id", "rec_id"]
CACHE = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
P = V11.P
DR03 = P / "op_t03full"
T01 = CACHE / "t01"
DR01 = T01 / "op_t01full"
LOG = OUT / "13_recall_t01.log"
RES = T01 / "rows_results.json"
THR_LO, THR_HI, CAP = 0.01, 0.03, PR.CAP
UNIVERSES = V.UNIVERSES
CAND_FILE = ROOT / "output_v11" / "candidate_pairs.tsv"
T5 = CACHE / "TRANSFERSAHIL5"
for d in (T01, DR01):
    d.mkdir(parents=True, exist_ok=True)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(*a):
    print(f"[{now()} rss={V.rss_gb():.1f}G]", *a, flush=True)


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def res_set(path: list[str], value):
    r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    d = r
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value
    RES.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


class Run:
    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def __enter__(self):
        V.MEM.start()
        V.MEM.reset()
        self.start, self.t0 = now(), time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        cmd = "python -m src.v1.t01_rows " + " ".join(sys.argv[1:])
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{self.start} | {now()} | {sec:.0f}s | {cmd} :: {self.what} | {status} | {nums} | "
                    f"out: {', '.join(self.outs) if self.outs else '-'} | peak_rss {V.MEM.run_peak:.1f}G\n")
        say("END", self.what, status, f"{sec:.0f}s", f"peak {V.MEM.run_peak:.1f}G")
        return False


def extra_expr() -> pl.Expr:
    return PR.keep_expr(THR_LO, CAP) & ~PR.keep_expr(THR_HI, CAP)


def ref_cols() -> list[str]:
    return pl.read_parquet(P / "rows_US_A.parquet", n_rows=1).columns


def _compare_rows(a: pl.DataFrame, b: pl.DataFrame, cols: list[str]) -> dict:
    """= baseline_v12full._compare_rows (copied: importing that module would re-pin its thread env)."""
    j = a.join(b, on=K, how="inner", suffix="_b")
    out = {"pairs_only_recomputed": a.join(b, on=K, how="anti").height,
           "pairs_only_cached": b.join(a, on=K, how="anti").height, "pairs_common": j.height,
           "dup_pairs_recomputed": a.height - a.select(K).unique().height,
           "dup_pairs_cached": b.height - b.select(K).unique().height}
    mism = {}
    for c in cols:
        if c in K:
            continue
        if c not in a.columns or c not in b.columns:
            mism[c] = "missing column"
            continue
        x, y = j[c], j[f"{c}_b"]
        if x.dtype != y.dtype:
            mism[c] = f"dtype {x.dtype} vs {y.dtype}"
            continue
        if x.dtype.is_float():
            xn, yn = x.fill_nan(None), y.fill_nan(None)
        else:
            xn, yn = x, y
        d = int(((xn != yn).fill_null(False) | (xn.is_null() != yn.is_null())).sum())
        if d:
            mism[c] = d
    out["cols_with_mismatch"] = mism
    out["cells_mismatched"] = sum(v for v in mism.values() if isinstance(v, int))
    out["identical"] = (out["pairs_only_cached"] == 0 and out["pairs_only_recomputed"] == 0
                        and out["dup_pairs_recomputed"] == 0 and out["dup_pairs_cached"] == 0 and not mism)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# train rows
# ---------------------------------------------------------------------------------------------------------------------
def stage_train_rows(universes=UNIVERSES):
    cols = ref_cols()
    _, fold_models = PR.load_models(P)
    spl = load_split()
    for U in universes:
        path, xpath = DR01 / f"train_rows_{U}.parquet", T01 / f"extra_train_{U}.parquet"
        if path.exists() and xpath.exists():
            say(f"train_rows {U}: done already")
            continue
        with Run(f"train_rows {U}: build_context over the full union -> cheap flags -> OOF pruner -> keep t01 minus "
                 f"t03 (extras) -> featurize; gates: t03 kept set == op_t03full rows, cached-query extras "
                 f"bit-identical to rows_{U}") as r:
            tm = {}
            t0 = time.time()
            s1, pool = V.frames_train(U)
            s1 = PR.attach_keys(s1, "train", ("s1",))
            pool = PR.attach_keys(pool, "train", ("s2", "s3"))
            cand = pl.read_parquet(V.V1 / f"cand_{U}.parquet")
            r.nums["union_pairs"] = cand.height
            c = V.build_context(cand, s1, pool)
            del cand
            gc.collect()
            tm["context_s"] = round(time.time() - t0, 1)
            c = c.filter(pl.col("fold") >= 1)
            tr_ids = spl.filter((pl.col("universe") == U) & (pl.col("role") == "train")).select("s1_id").sort("s1_id")
            qsel = (s1.select(pl.col("q").cast(pl.Int32), pl.col("entity_id").alias("s1_id"))
                    .join(tr_ids, on="s1_id", how="semi").select("q"))
            assert c.join(qsel, on="q", how="anti").height == 0, "a fold>=1 union pair of a non-training query"
            r.nums.update(train_union_pairs=c.height, train_queries=qsel.height)
            t0 = time.time()
            codes = PR.encode(s1, pool)
            kept, k03 = [], []
            for k in (1, 2, 3, 4):
                ck = c.filter(pl.col("fold") == k)
                n_union = ck.height
                qi, ri = ck["q"].to_numpy().astype(np.int64), ck["r"].to_numpy().astype(np.int64)
                eq = PR.eq_features(qi, ri, codes, [f for f in V11.PRUNER_FEATS if f in PR.ALL_EQ])
                X = PR.matrix(ck, eq, V11.PRUNER_FEATS)
                pp = PR.predict(fold_models[k], X)          # OOF: pruner model k never saw fold k
                del X, eq, qi, ri
                rid = pool["entity_id"].gather(ck["r"])
                rk = PR.rank_in_query(pl.DataFrame({"q": ck["q"], "pp": pp, "rec_id": rid}), qcol="q")
                ck = ck.with_columns(pp=pl.Series(pp), rk_pp=rk)
                sid = s1["entity_id"].gather(ck["q"])
                k03.append(pl.DataFrame({"s1_id": sid, "rec_id": rid, "pp": ck["pp"], "rk_pp": ck["rk_pp"]})
                           .filter(PR.keep_expr(THR_HI, CAP)).select(*K))
                n01 = int(ck.select(PR.keep_expr(THR_LO, CAP).sum()).item())
                ck = ck.filter(extra_expr())
                kept.append(ck)
                r.nums[f"f{k}_union"] = n_union
                r.nums[f"f{k}_kept03"] = k03[-1].height
                r.nums[f"f{k}_kept01"] = n01
                r.nums[f"f{k}_extra"] = ck.height
                say(f"  {U} fold {k}: kept t03 {k03[-1].height:,}, t01 {n01:,}, extras {ck.height:,}")
                del ck, pp, rk, rid, sid
                gc.collect()
            del c, codes
            gc.collect()
            tm["prune_s"] = round(time.time() - t0, 1)
            # gate (a): the recomputed t03 kept set == op_t03full's training rows of U (production reproducibility)
            k03 = pl.concat(k03)
            t03 = pl.read_parquet(DR03 / f"train_rows_{U}.parquet")
            assert t03.columns == cols, (t03.columns, cols)
            r.nums["t03_only_recomputed"] = k03.join(t03.select(K), on=K, how="anti").height
            r.nums["t03_only_cached"] = t03.select(K).join(k03, on=K, how="anti").height
            assert r.nums["t03_only_recomputed"] == 0 and r.nums["t03_only_cached"] == 0, "t03 kept set differs"
            del k03
            kc = pl.concat(kept).sort("q", "r")
            del kept
            r.nums.update(extra_pairs=kc.height, extra_queries=kc["q"].n_unique(),
                          extra_pos=int(kc["y"].sum()), extra_pos_rate=float(kc["y"].cast(pl.Float64).mean()))
            t0 = time.time()
            xs1, xpool = XF.prepare(*XF.load_universe_frames(U))
            rows = []
            for i, cc in enumerate(V.query_chunks(kc, 60_000)):
                F = V.featurize(cc, s1, pool, xs1, xpool)
                rows.append(F.select(cols))
                if i % 5 == 0:
                    say(f"  {U} featurized chunk {i}: {F.height:,} pairs")
                del F
                gc.collect()
            rows = pl.concat(rows)
            tm["pair_features_s"] = round(time.time() - t0, 1)
            del kc, xs1, xpool, s1, pool
            gc.collect()
            # gate (b): extras of v1's 400K cached queries bit-identical to rows_<U> (loosest op t003 -> filter)
            cached = pl.read_parquet(P / f"rows_{U}.parquet").filter((pl.col("fold") >= 1) & extra_expr())
            cq = cached.select("s1_id").unique()
            rec = rows.join(cq, on="s1_id", how="semi")
            cmp = _compare_rows(rec, cached, cols)
            say(f"  {U} cached-vs-recomputed extras: {cmp}")
            r.nums.update(cached_queries=cq.height, cached_extra_rows=cached.height,
                          cells_mismatched=cmp["cells_mismatched"], bit_identical=cmp["identical"])
            assert cmp["identical"], f"{U}: recomputed extra rows differ from rows_{U}: {cmp}"
            new = rows.join(cq, on="s1_id", how="anti")
            extras = pl.concat([cached.select(cols), new.select(cols)], how="vertical").sort(*K)
            assert extras.join(t03.select(K), on=K, how="semi").height == 0, "an extra pair is a t03 pair"
            final = pl.concat([t03, extras], how="vertical").sort(*K)
            assert final.select(K).unique().height == final.height
            assert final["s1_id"].n_unique() == t03["s1_id"].n_unique()   # top-1 rule: every query already in t03
            final.write_parquet(path)
            extras.select(*K, "fold", "y", "pp", "rk_pp").with_columns(universe=pl.lit(U)).write_parquet(xpath)
            r.nums.update(rows_t03=t03.height, rows_t01=final.height, rows_new=new.height,
                          t01_per_query=final.height / final["s1_id"].n_unique(), **tm)
            r.outs += [rel(path), rel(xpath)]
            res_set(["train_rows", U], dict(r.nums))
            del rows, rec, cached, new, extras, final, t03
            gc.collect()
    if all((T01 / f"extra_train_{U}.parquet").exists() for U in UNIVERSES):
        x = pl.concat([pl.read_parquet(T01 / f"extra_train_{U}.parquet") for U in UNIVERSES])
        x.write_parquet(T01 / "extra_pairs_train.parquet")
        nq = load_split().filter(pl.col("role") == "train").height
        summ = dict(pairs=x.height, queries_with_extra=x["s1_id"].n_unique(), train_queries=nq,
                    extra_per_query=x.height / nq, pos=int(x["y"].sum()), pos_rate=float(x["y"].cast(pl.Float64).mean()),
                    per_fold={str(k): int((x["fold"] == k).sum()) for k in (1, 2, 3, 4)})
        res_set(["train_rows", "summary"], summ)
        say("extra_pairs_train summary", summ)


# ---------------------------------------------------------------------------------------------------------------------
# val + test extras
# ---------------------------------------------------------------------------------------------------------------------
def stage_val():
    with Run("val extras: fold-0 pairs of rows_<U> with keep_expr(0.01) & ~keep_expr(0.03) (full pruner pp)") as r:
        out, tot = [], {}
        for U in UNIVERSES:
            pp = pl.read_parquet(P / f"pp_{U}.parquet").filter(pl.col("fold") == 0)
            x = pp.filter(extra_expr()).select(*K, "fold", "y", "pp", "rk_pp").with_columns(universe=pl.lit(U))
            rows = pl.read_parquet(P / f"rows_{U}.parquet", columns=K + ["fold"]).filter(pl.col("fold") == 0)
            assert x.join(rows, on=K, how="anti").height == 0, "a val extra pair without cached features"
            nq = pp["s1_id"].n_unique()
            tot[U] = dict(union=pp.height, kept03=int(pp.select(PR.keep_expr(THR_HI, CAP).sum()).item()),
                          kept01=int(pp.select(PR.keep_expr(THR_LO, CAP).sum()).item()), extra=x.height, queries=nq,
                          true_union=int(pp["y"].sum()),
                          true03=int(pp.filter(PR.keep_expr(THR_HI, CAP))["y"].sum()),
                          true01=int(pp.filter(PR.keep_expr(THR_LO, CAP))["y"].sum()), extra_true=int(x["y"].sum()))
            out.append(x)
            del pp, rows
        x = pl.concat(out)
        x.write_parquet(T01 / "extra_pairs_val.parquet")
        nq = sum(v["queries"] for v in tot.values())
        summ = dict(tot, all=dict(extra=x.height, queries=nq, extra_per_s1=x.height / nq,
                                  kept03_per_s1=sum(v["kept03"] for v in tot.values()) / nq,
                                  kept01_per_s1=sum(v["kept01"] for v in tot.values()) / nq,
                                  extra_true=int(x["y"].sum()),
                                  true_recovered=sum(v["true01"] - v["true03"] for v in tot.values())))
        res_set(["val"], summ)
        r.nums.update(**summ["all"])
        r.outs.append(rel(T01 / "extra_pairs_val.parquet"))
        say("val summary", summ)


def read_tsv_pairs(path: Path, col: str) -> pl.DataFrame:
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)
    assert df.columns == ["source1_entity_id", col], df.columns
    return (df.with_columns(pl.col(col).fill_null("").str.split(",")).explode(col).filter(pl.col(col) != "")
            .select(s1_id="source1_entity_id", rec_id=col))


def stage_test():
    with Run("test extras: keep_expr(0.01) & ~keep_expr(0.03) on the hand-off test pruner scores "
             "(TRANSFERSAHIL5 = production context + pruner_full on the cached test union); t03 rule must reproduce "
             "output_v11/candidate_pairs.tsv exactly") as r:
        cand = read_tsv_pairs(CAND_FILE, "candidate_entity_ids")
        s1 = pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "country"])
        out, tot = [], {}
        for ctry in ("US", "India", "France"):
            k = pl.read_parquet(T5 / f"pp_test_{ctry}.parquet")
            ids = s1.filter(pl.col("country") == ctry).select(s1_id="entity_id")
            n = ids.height
            assert k.join(ids, on="s1_id", how="anti").height == 0
            kept = k.filter(PR.keep_expr(THR_HI, CAP)).select(K)
            ref = cand.join(ids, on="s1_id", how="semi")
            d1, d2 = kept.join(ref, on=K, how="anti").height, ref.join(kept, on=K, how="anti").height
            assert d1 == 0 and d2 == 0 and kept.height == ref.height, (ctry, d1, d2)
            x = k.filter(extra_expr()).select(*K, "pp", "rk_pp").with_columns(country=pl.lit(ctry))
            tot[ctry] = dict(s1=n, kept03=kept.height, kept03_per_s1=kept.height / n, extra=x.height,
                             extra_per_s1=x.height / n, kept01=kept.height + x.height,
                             kept01_per_s1=(kept.height + x.height) / n, t03_match_candidate_file=True,
                             extra_pp_min=float(x["pp"].min()), extra_pp_max=float(x["pp"].max()))
            out.append(x)
            say(f"  {ctry}: {tot[ctry]}")
            del k, kept, ref
        x = pl.concat(out)
        x.write_parquet(T01 / "extra_pairs_test.parquet")
        usin = {c: tot[c] for c in ("US", "India")}
        n = sum(v["s1"] for v in usin.values())
        nall = sum(v["s1"] for v in tot.values())
        summ = dict(tot, US_India=dict(s1=n, extra=sum(v["extra"] for v in usin.values()),
                                       extra_per_s1=sum(v["extra"] for v in usin.values()) / n,
                                       kept03_per_s1=sum(v["kept03"] for v in usin.values()) / n,
                                       kept01_per_s1=sum(v["kept01"] for v in usin.values()) / n),
                    all=dict(s1=nall, extra=x.height, extra_per_s1=x.height / nall,
                             kept03_per_s1=sum(v["kept03"] for v in tot.values()) / nall,
                             kept01_per_s1=sum(v["kept01"] for v in tot.values()) / nall))
        res_set(["test"], summ)
        r.nums.update(**{f"{c}_extra": tot[c]["extra"] for c in tot}, **summ["all"])
        r.outs.append(rel(T01 / "extra_pairs_test.parquet"))
        say("test summary", summ)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "train_rows":
        stage_train_rows(tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else UNIVERSES)
    elif st == "val":
        stage_val()
    elif st == "test":
        stage_test()
    else:
        raise SystemExit(f"unknown stage {st}")
    say(f"process peak RSS {V.MEM.peak:.1f} GB")
