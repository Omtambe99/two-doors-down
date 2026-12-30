"""t01 chain, feature tables for op t01full_ce2x (src/v1/t01_x_common.py has the configuration).

  python -m src.v1.t01_x_features cexl
      Incoming xlm-roberta scores of the t01 EXTRA pairs (T01_CEXL_PATH, default
      data_cache/cexl/t01/ce_extra_cexl_t01.parquet) + the production table data_cache/cexl/ce_extra_cexl.parquet
      (19,557,913 t03 pairs: train OOF, val, test) -> data_cache/t01/cexl_extra_t01.parquet
      (s1_id, rec_id, cexl, cexl_gap_q with the gap = max cexl of the query's pairs - cexl over the t01 kept set, the
      way src/v1/t01_ce.py build recomputed ce_gap_q).
      CONTRACT of the incoming file(s): parquet with columns s1_id, rec_id (strings) and cexl (float logit; a column
      named `logit` is accepted as cexl) covering, together with the companion files of the same folder
      (ce_extra_cexl_t01_testx / cexl_extras_test / ce_extra_cexl_t01_withtest / ce_extra_cexl_t01all /
      cexl_extras_{train,val}.parquet, as src/v1/cexl_score_extras.py and cloud_ce_xl_v2 write them), every pair of
      data_cache/t01/extra_pairs_train.parquet (1,777,069; group A rows = folds 1-2 scored by model B, folds 3-4 by
      model A), extra_pairs_val.parquet (443,230; mean of A and B) and the US + India rows of extra_pairs_test.parquet
      (1,507,354; mean of A and B).  Waits up to T01_CEXL_WAIT_MIN (30) minutes for a companion still being written.
      Other rows (France test extras, or the old t03 pairs) may be present: they are dropped (France stays at t03 in
      this build; old pairs keep the production values of ce_extra_cexl.parquet, the agreement is logged).
  python -m src.v1.t01_x_features cexlnan      (T01_VARIANT must be set, tools_t01nan_chain.ps1 uses "nanx")
      No-cloud variant of `cexl`: the production table (19,557,913 t03 pairs, values and cexl_gap_q unchanged) + every
      required t01 extra pair (train 1,777,069, val 443,230, US + India test 1,507,354) with cexl = cexl_gap_q = null,
      i.e. LightGBM's missing value -> data_cache/t01/<variant>/cexl_extra_t01.parquet.  The extras are missing in
      training, val and test alike, so the feature stays consistent: the model learns the extras from ce2 + the 72
      features (the ce2-only proxy t01full_ce2 measured +0.00045 with rc for these candidates) and keeps the full
      xlm-roberta signal on every t03 pair.
  python -m src.v1.t01_x_features ce2test
      ce2 (MiniLM cross-encoder v2, data_cache/ce2/model_full; never saw fold 0 or the test) scores the US + India
      test extras (T01_CE_DEVICE cuda|cpu) -> data_cache/t01/ce2_extra_test.parquet (s1_id, rec_id, ce);
      data_cache/t01/ce_extra_t01.parquet (t03 train OOF + val + test, t01 train + val extras; test rows at t03) +
      these -> data_cache/t01/ce_extra_t01_full.parquet, ce_gap_q recomputed over the t01 set (test US/India queries
      now include their extras; every other row keeps its value exactly).  Self-check: 2,000 val extras rescored and
      compared with data_cache/t01/ce2_extra_val.parquet (t01_ce.py val, GPU bf16).
Smoke (T01_SMOKE=1): outputs in the scratch dir; the test extras are restricted to the sampled test S1.
"""
from __future__ import annotations

from src.v1 import t01_x_common as C  # noqa: I001  (thread env first)

import gc  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

K = C.K
say = C.say


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def required_extra_keys() -> dict[str, pl.DataFrame]:
    tr = pl.read_parquet(C.T01_REAL / "extra_pairs_train.parquet", columns=K)
    va = pl.read_parquet(C.T01_REAL / "extra_pairs_val.parquet", columns=K)
    te = pl.read_parquet(C.T01_REAL / "extra_pairs_test.parquet").filter(pl.col("country").is_in(["US", "India"]))
    te = te.select(*K)
    return {"train": tr, "val": va, "test_usin": te}


def gap_over_query(x: pl.DataFrame, col: str) -> pl.DataFrame:
    return x.with_columns((pl.col(col).max().over("s1_id") - pl.col(col)).cast(pl.Float32).alias(f"{col}_gap_q"))


# ---------------------------------------------------------------------------------------------------------------------
# cexl
# ---------------------------------------------------------------------------------------------------------------------
# companion files next to the incoming file that may hold the TEST extras (src/v1/cexl_score_extras.py writes
# ce_extra_cexl_t01.parquet without them + ce_extra_cexl_t01_withtest.parquet; cloud_ce_xl_v2 writes
# ce_extra_cexl_t01_testx.parquet / ce_extra_cexl_t01all.parquet); used in this order until every required pair is covered
COMPANIONS = ["ce_extra_cexl_t01_testx.parquet", "cexl_extras_test.parquet", "ce_extra_cexl_t01_withtest.parquet",
              "ce_extra_cexl_t01all.parquet", "cexl_extras_train.parquet", "cexl_extras_val.parquet"]
WAIT_MIN = float(os.environ.get("T01_CEXL_WAIT_MIN", "30"))


def read_cexl(path: Path) -> pl.DataFrame:
    d = pl.read_parquet(path)
    if "cexl" not in d.columns and "logit" in d.columns:
        d = d.rename({"logit": "cexl"})
    assert {"s1_id", "rec_id", "cexl"} <= set(d.columns), f"{path}: columns {d.columns}"
    d = d.select(pl.col("s1_id").cast(pl.String), pl.col("rec_id").cast(pl.String), pl.col("cexl").cast(pl.Float32))
    assert d.select(K).unique().height == d.height, f"duplicate pairs in {path}"
    assert d["cexl"].null_count() == 0 and int(d["cexl"].is_nan().sum()) == 0, f"null / NaN cexl in {path}"
    return d


def missing_of(inc: pl.DataFrame, req: dict) -> dict:
    return {name: k.join(inc, on=K, how="anti").height for name, k in req.items()}


def load_incoming(req: dict, r) -> pl.DataFrame:
    """The incoming file, plus companion files (same folder) until the required extra pairs are all covered; waits up
    to T01_CEXL_WAIT_MIN minutes for a companion still being written."""
    t0 = time.time()
    while True:
        inc = read_cexl(C.CEXL_IN)
        srcs, dis = [C.CEXL_IN.name], 0.0
        miss = missing_of(inc, req)
        for name in COMPANIONS:
            if sum(miss.values()) == 0:
                break
            p = C.CEXL_IN.parent / name
            if not p.exists() or p.resolve() == C.CEXL_IN.resolve():
                continue
            try:
                d = read_cexl(p)
            except Exception as e:  # noqa: BLE001  (a companion still being written)
                say(f"  companion {p.name} not readable yet: {str(e)[:120]}")
                continue
            ov = d.join(inc.select(*K, prev=pl.col("cexl")), on=K, how="inner")
            if ov.height:
                dis = max(dis, float((ov["cexl"] - ov["prev"]).abs().max()))
            inc = pl.concat([inc, d.join(inc.select(K), on=K, how="anti")])
            srcs.append(name)
            miss = missing_of(inc, req)
        r.nums.update(sources=str(srcs), source_disagreement_maxabs=dis, incoming_rows=inc.height,
                      **{f"missing_{n}": v for n, v in miss.items()})
        if sum(miss.values()) == 0:
            return inc
        if (time.time() - t0) / 60 > WAIT_MIN:
            raise AssertionError(f"incoming cexl files lack required extra pairs after {WAIT_MIN:.0f} min: {miss}; "
                                 f"sources {srcs} in {C.CEXL_IN.parent}")
        say(f"  waiting for the cexl of the missing extras {miss} (sources so far {srcs}; companions "
            f"{[n for n in COMPANIONS if (C.CEXL_IN.parent / n).exists()]})")
        time.sleep(60)


def stage_cexl():
    out = C.CEXL_T01
    with C.Run(f"cexl: incoming {C.rel(C.CEXL_IN)} (+ companions for the test extras) + production "
               f"{C.rel(C.CEXL_PROD)} -> {C.rel(out)} (cexl_gap_q over the t01 set)") as r:
        assert C.CEXL_IN.exists(), f"incoming cexl file missing: {C.CEXL_IN}"
        req = required_extra_keys()
        need = pl.concat(list(req.values()))
        assert need.unique().height == need.height
        r.nums["required_pairs"] = need.height
        inc = load_incoming(req, r)
        r.nums["incoming_sha256"] = sha256(C.CEXL_IN)[:16]
        prod = pl.read_parquet(C.CEXL_PROD, columns=[*K, "cexl", "cexl_gap_q"])
        assert prod.height == 19_557_913, prod.height
        # overlap with the production pairs (informational; the production values are kept)
        ov = inc.join(prod.select(*K, prod_cexl=pl.col("cexl")), on=K, how="inner")
        r.nums["overlap_with_prod"] = ov.height
        if ov.height:
            r.nums["overlap_maxabs"] = float((ov["cexl"] - ov["prod_cexl"]).abs().max())
        del ov
        new = inc.join(need, on=K, how="semi")
        r.nums["dropped_other_rows"] = inc.height - new.height      # production pairs, France test extras, anything else
        assert new.join(prod.select(K), on=K, how="semi").height == 0, "a required extra pair is a production pair"
        assert new.height == need.height
        del inc
        allx = pl.concat([prod.select(*K, "cexl"), new.select(*K, "cexl")])
        assert allx.select(K).unique().height == allx.height
        o = gap_over_query(allx, "cexl").select(*K, "cexl", "cexl_gap_q")
        del allx
        touched = new.select("s1_id").unique()
        j = prod.join(o, on=K, how="inner", suffix="_new")
        assert j.height == prod.height
        jt, ju = j.join(touched, on="s1_id", how="semi"), j.join(touched, on="s1_id", how="anti")
        r.nums.update(rows=o.height, rows_prod=prod.height, rows_new=new.height, queries_with_extras=touched.height,
                      untouched_rows=ju.height,
                      untouched_gap_maxabs=float((ju["cexl_gap_q"] - ju["cexl_gap_q_new"]).abs().max()),
                      untouched_cexl_maxabs=float((ju["cexl"] - ju["cexl_new"]).abs().max()),
                      touched_rows=jt.height,
                      touched_gap_min_delta=float((jt["cexl_gap_q_new"] - jt["cexl_gap_q"]).min()),
                      touched_rows_gap_changed=int(((jt["cexl_gap_q_new"] - jt["cexl_gap_q"]).abs() > 0).sum()),
                      extra_is_query_max=int((o.join(new.select(K), on=K, how="semi")["cexl_gap_q"] == 0).sum()),
                      new_cexl_mean=float(new["cexl"].mean()), new_cexl_min=float(new["cexl"].min()),
                      new_cexl_max=float(new["cexl"].max()))
        assert r.nums["untouched_gap_maxabs"] == 0 and r.nums["untouched_cexl_maxabs"] == 0
        assert r.nums["touched_gap_min_delta"] >= -1e-6, r.nums
        assert o["cexl"].null_count() == 0 and o["cexl_gap_q"].null_count() == 0
        out.parent.mkdir(parents=True, exist_ok=True)
        o.write_parquet(out)
        r.outs.append(C.rel(out))
        C.res_set(["features", "cexl"], dict(r.nums, incoming=str(C.CEXL_IN)))


# ---------------------------------------------------------------------------------------------------------------------
# ce2 on the test extras (device-agnostic scorer: same tokenizer / packing / batching as src/v1/ce_features.py)
# ---------------------------------------------------------------------------------------------------------------------
def load_ce2(device: str):
    from transformers import AutoModelForSequenceClassification
    import torch
    from src.v1 import ce_features as CEF
    torch.set_num_threads(C.N_THREADS)
    tok = CEF.load_tokenizer()
    m = AutoModelForSequenceClassification.from_pretrained(str(C.CE2 / "model_full"), num_labels=1).to(device).eval()
    return m, tok


def score_ce2(model, tok, a: list[str], b: list[str], device: str, tag: str = "", chunk: int = 100_000) -> np.ndarray:
    import torch
    from src.v1 import ce_features as CEF
    batch = CEF.BATCH_INFER if device == "cuda" else 64
    n = len(a)
    out = np.empty(n, np.float32)
    t0 = time.time()
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    for i in range(0, n, chunk):
        flat, offs = CEF.tokenize(tok, a[i:i + chunk], b[i:i + chunk])
        m = len(offs) - 1
        lens = offs[1:] - offs[:-1]
        order = np.argsort(lens, kind="stable")
        part = np.empty(m, np.float32)
        with torch.no_grad(), ctx:
            for j in range(0, m, batch):
                idx = order[j:j + batch]
                ids, mask = CEF.pad_batch(flat, offs, idx)
                lg = model(input_ids=torch.from_numpy(ids).to(device),
                           attention_mask=torch.from_numpy(mask).to(device)).logits.squeeze(-1)
                part[idx] = lg.float().cpu().numpy()
        out[i:i + m] = part
        say(f"  {tag} scored {min(i + chunk, n):,}/{n:,} ({min(i + chunk, n) / (time.time() - t0):.0f} pairs/s)")
        if device == "cuda":
            torch.cuda.empty_cache()
    return out


def stage_ce2test():
    from src.v1 import ce_features as CEF
    out_x, out_full = C.CE2_TEST_X, C.CE_FULL
    with C.Run(f"ce2test: ce2 model_full on the {'/'.join(C.COUNTRIES)} test extras ({C.CE_DEVICE}) -> "
               f"{C.rel(out_x)}; {C.rel(C.CE_T01)} + these -> {C.rel(out_full)} (ce_gap_q over the t01 set)") as r:
        keys = pl.read_parquet(C.T01_REAL / "extra_pairs_test.parquet").filter(pl.col("country").is_in(C.COUNTRIES))
        if C.SMOKE:
            keys = pl.concat([keys.filter(pl.col("country") == c).join(C.smoke_test_ids(c), on="s1_id", how="semi")
                              for c in C.COUNTRIES])
        keys = keys.select(*K, "country").sort(*K)
        r.nums["pairs"] = keys.height
        model, tok = load_ce2(C.CE_DEVICE)
        # self-check against t01_ce.py's GPU scores of the val extras
        chk = pl.read_parquet(C.T01_REAL / "ce2_extra_val.parquet").sort(*K).head(2000)
        xt = CEF.attach_text(chk.select(*K), "train")
        sc = score_ce2(model, tok, xt["a"].to_list(), xt["b"].to_list(), C.CE_DEVICE, "self-check")
        d = np.abs(sc - chk["ce"].to_numpy())
        r.nums.update(check_pairs=chk.height, check_maxabs=float(d.max()), check_meanabs=float(d.mean()),
                      check_corr=float(np.corrcoef(sc, chk["ce"].to_numpy())[0, 1]))
        assert r.nums["check_corr"] > 0.999 and r.nums["check_meanabs"] < 0.15, r.nums   # bf16 GPU vs this device
        if out_x.exists() and pl.read_parquet(out_x, columns=K).join(keys, on=K, how="inner").height == keys.height:
            say(f"{out_x} exists with every pair: kept")
            o = pl.read_parquet(out_x)
        else:
            x = CEF.attach_text(keys.select(*K), "test")
            t0 = time.time()
            sc = score_ce2(model, tok, x["a"].to_list(), x["b"].to_list(), C.CE_DEVICE, "test extras")
            r.nums["pairs_per_s"] = round(keys.height / max(time.time() - t0, 1e-9))
            del x
            o = keys.select(*K).with_columns(ce=pl.Series(sc, dtype=pl.Float32))
            assert o["ce"].null_count() == 0 and int(o["ce"].is_nan().sum()) == 0
            o.write_parquet(out_x)
        del model, tok
        gc.collect()
        for c in C.COUNTRIES:
            z = o.join(keys.filter(pl.col("country") == c).select(K), on=K, how="semi")
            r.nums[f"{c}_pairs"] = z.height
            r.nums[f"{c}_ce_mean"] = float(z["ce"].mean())
            r.nums[f"{c}_share_ce_ge0"] = float((z["ce"] >= 0).mean())
        old = pl.read_parquet(C.CE_T01)
        assert o.join(old.select(K), on=K, how="semi").height == 0, "a test extra pair is already in ce_extra_t01"
        allx = pl.concat([old.select(*K, "ce"), o.select(*K, "ce")])
        assert allx.select(K).unique().height == allx.height
        full = gap_over_query(allx, "ce").select(*K, "ce", "ce_gap_q")
        del allx
        touched = o.select("s1_id").unique()
        j = old.join(full, on=K, how="inner", suffix="_new")
        assert j.height == old.height
        jt, ju = j.join(touched, on="s1_id", how="semi"), j.join(touched, on="s1_id", how="anti")
        r.nums.update(rows=full.height, rows_old=old.height, rows_new=o.height, queries_with_test_extras=touched.height,
                      untouched_rows=ju.height,
                      untouched_gap_maxabs=float((ju["ce_gap_q"] - ju["ce_gap_q_new"]).abs().max()),
                      untouched_ce_maxabs=float((ju["ce"] - ju["ce_new"]).abs().max()),
                      touched_rows=jt.height, touched_gap_min_delta=float((jt["ce_gap_q_new"] - jt["ce_gap_q"]).min()),
                      touched_rows_gap_changed=int(((jt["ce_gap_q_new"] - jt["ce_gap_q"]).abs() > 0).sum()),
                      extra_is_query_max=int((full.join(o.select(K), on=K, how="semi")["ce_gap_q"] == 0).sum()))
        assert r.nums["untouched_gap_maxabs"] == 0 and r.nums["untouched_ce_maxabs"] == 0
        assert r.nums["touched_gap_min_delta"] >= -1e-6, r.nums
        full.write_parquet(out_full)
        r.outs += [C.rel(out_x), C.rel(out_full)]
        C.res_set(["features", "ce2test"], dict(r.nums, device=C.CE_DEVICE))


def stage_cexlnan():
    out = C.CEXL_T01
    assert C.VARIANT and not C.SMOKE, "cexlnan writes a variant tree only: set T01_VARIANT (e.g. nanx)"
    with C.Run(f"cexlnan: production {C.rel(C.CEXL_PROD)} + every t01 extra pair with cexl = cexl_gap_q = null "
               f"(missing) -> {C.rel(out)}") as r:
        req = required_extra_keys()
        need = pl.concat(list(req.values()))
        assert need.unique().height == need.height
        prod = pl.read_parquet(C.CEXL_PROD, columns=[*K, "cexl", "cexl_gap_q"])
        assert prod.height == 19_557_913, prod.height
        assert prod["cexl"].null_count() == 0 and prod["cexl_gap_q"].null_count() == 0
        assert need.join(prod.select(K), on=K, how="semi").height == 0, "a required extra pair is a production pair"
        new = need.select(pl.col("s1_id").cast(pl.String), pl.col("rec_id").cast(pl.String)).with_columns(
            pl.lit(None, dtype=prod.schema["cexl"]).alias("cexl"),
            pl.lit(None, dtype=prod.schema["cexl_gap_q"]).alias("cexl_gap_q"))
        o = pl.concat([prod.select(pl.col("s1_id").cast(pl.String), pl.col("rec_id").cast(pl.String), "cexl",
                                   "cexl_gap_q"), new])
        assert o.select(K).unique().height == o.height == prod.height + need.height
        assert o["cexl"].null_count() == need.height and o["cexl_gap_q"].null_count() == need.height
        r.nums.update(rows=o.height, rows_prod=prod.height, rows_missing=need.height,
                      **{f"missing_{n}": k.height for n, k in req.items()})
        out.parent.mkdir(parents=True, exist_ok=True)
        o.write_parquet(out)
        r.outs.append(C.rel(out))
        C.res_set(["features", "cexl"], dict(r.nums, incoming="none (cexlnan: extras missing)"))


STAGES = {"cexl": stage_cexl, "cexlnan": stage_cexlnan, "ce2test": stage_ce2test}

if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        STAGES[st]()
        gc.collect()
