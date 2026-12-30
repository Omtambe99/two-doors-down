"""BM_A step 2a: proposals + label-free features (identical code for val/train universes and test countries).

Proposals from the P2 reverse blocking (rev_*.parquet): record's rank rk <= RKMAX, pair NOT in the blocking union.
Features:
  rb_*  : cos, rk, record's 1st/2nd/3rd best cos (c1,c2,c3), margin cos - best other cos, # proposals received by the
          S1 (rb_s1n), record address empty.  (No record-side union flags: the val/train union covers only fold 0 + a
          subsample of training S1s, so such flags would differ from test.)
  s1 ctx: pre-pruner pp of the S1's own union (pp_top1, pp_top2, n_kept by the t03 rule), from rows with pp >= 0.003
  s1text (universe S1-text counts), f4feats (build + anum + extra + df), recovery/B1 fuzzy (rapidfuzz sims)
  python rb_feats.py IN|US_A|US_B|test_US|test_India
"""
from __future__ import annotations
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os, sys, time
os.environ.setdefault("POLARS_MAX_THREADS", "8")
sys.path.insert(0, _TM_ROOT + "/ber_stage3")
sys.path.insert(0, _TM_ROOT + "/recovery/B1")
import polars as pl
import f4feats
import s1text
from feats import fuzzy

D = _TM_ROOT + "/ber_stage3/data/"
O = os.environ.get("RB_OUT", _TM_ROOT + "/bmiss/BM_A/")
K = ["s1_id", "rec_id"]
RKMAX = int(os.environ.get("RB_RKMAX", "3"))
GAPMAX = float(os.environ.get("RB_GAP", "-1"))   # v2: also ranks 4..RKMAX when c1 - cos <= GAPMAX


P2 = _TM_P2 + "/"


def val_pool(u):
    """val_split universe record pool: IN = all train-India records; US_A/US_B = owned by the universe's S1s + donated
    to it + ALL US orphans (conservative)."""
    spl = pl.read_parquet(D + "val_split_s1_ids.parquet", columns=["s1_id", "universe", "donor_to"])
    rc = pl.concat([pl.read_parquet(P2 + f"norm_train_s{k}.parquet", columns=["entity_id", "country"]) for k in (2, 3)])
    rc = rc.filter(pl.col("country") == ("India" if u == "IN" else "US")).select(pl.col("entity_id").alias("rec_id"))
    if u == "IN":
        return rc
    gt = pl.read_parquet(D + "train_gt_pairs.parquet", columns=["s1_id", "rec_id"]).join(spl, on="s1_id", how="left")
    owned = gt.filter((pl.col("universe") == u) | (pl.col("donor_to") == u)).select("rec_id").unique()
    orph = rc.join(gt.select("rec_id"), on="rec_id", how="anti")
    return pl.concat([owned, orph]).unique()


def rev(u):
    """P2 reverse blocking (record -> top-10 S1 by name+address TF-IDF cosine within the universe; P2 code).
    val/train: rev_IN (P2 IN == val_split IN exactly); US: rev_US_A + rev_US_B (P2 US universes, same size as test US,
    S1 membership differs from val_split) restricted to val_split-U S1s and the val_split-U record pool.
    test: rev_test_<c>.  -> rec_id, s1_id, cos, rk + record-level c1/c2/c3."""
    if u.startswith("test_"):
        fs = [f"rev_test_{u[5:]}"]
    elif u == "IN":
        fs = ["rev_IN"]
    else:
        fs = ["rev_US_A", "rev_US_B"]
    out = []
    for f in fs:
        r = pl.read_parquet(P2 + f + ".parquet").rename({"cand_id": "rec_id", "query_id": "s1_id", "rv_cos": "cos", "rv_rank": "rk"})
        r = r.sort(["rec_id", "rk"]).with_columns(
            rb_c1=pl.col("cos").first().over("rec_id"),
            rb_c2=pl.col("cos").get(1, null_on_oob=True).over("rec_id").fill_null(0.0),
            rb_c3=pl.col("cos").get(2, null_on_oob=True).over("rec_id").fill_null(0.0),
            rb_c10=pl.col("cos").last().over("rec_id"))
        r = r.filter((pl.col("rk") <= 3) | ((pl.col("rk") <= RKMAX) & (pl.col("rb_c1") - pl.col("cos") <= GAPMAX)))
        if not u.startswith("test_") and u != "IN":
            spl = pl.read_parquet(D + "val_split_s1_ids.parquet", columns=["s1_id", "universe"]).filter(pl.col("universe") == u)
            r = r.join(spl.select("s1_id"), on="s1_id", how="semi")
        out.append(r)
    r = pl.concat(out)
    if not u.startswith("test_"):
        r = r.join(val_pool(u), on="rec_id", how="semi")
    return r


def proposals(u: str) -> pl.DataFrame:
    r = rev(u)
    un = union(u).with_columns(in_union=pl.lit(True))
    r = r.join(un, on=K, how="left").with_columns(pl.col("in_union").fill_null(False))
    r = r.with_columns(rb_marg=pl.when(pl.col("rk") == 1).then(pl.col("cos") - pl.col("rb_c2"))
                       .otherwise(pl.col("cos") - pl.col("rb_c1")))
    p = r.filter(~pl.col("in_union")).drop("in_union")
    split = "test" if u.startswith("test_") else "train"
    ae = pl.concat([pl.read_parquet(P2 + f"norm_{split}_s{k}.parquet", columns=["entity_id", "a_empty"]) for k in (2, 3)])
    p = p.join(ae.select(pl.col("entity_id").alias("rec_id"), pl.col("a_empty").fill_null(False).cast(pl.Int8).alias("rb_aempty")),
               on="rec_id", how="left")
    return p.rename({"cos": "rb_cos", "rk": "rb_rk"}).with_columns(pl.col("rb_rk").cast(pl.Int8))


def union(u):
    if u.startswith("test_"):
        return pl.read_parquet(D + f"prepruner/pre_pruner_test/cand_test_{u[5:]}.parquet", columns=K)
    return pl.read_parquet(D + f"prepruner/pre_pruner_val_train/pp_{u}.parquet", columns=K)


def s1ctx(u, s1s):
    if u.startswith("test_"):
        pp = pl.read_parquet(D + f"prepruner/pp_test/pp_test_{u[5:]}.parquet", columns=["s1_id", "pp"])
    else:
        pp = pl.read_parquet(D + f"prepruner/pre_pruner_val_train/pp_{u}.parquet", columns=["s1_id", "pp"])
    pp = pp.join(s1s, on="s1_id", how="semi").filter(pl.col("pp") >= 0.003)
    return pp.group_by("s1_id").agg(
        s1_pp1=pl.col("pp").max(), s1_pp2=pl.col("pp").sort(descending=True).get(1, null_on_oob=True),
        s1_nk=((pl.col("pp") >= 0.03).sum().clip(1, 10)).cast(pl.Int8))


def main(u):
    t0 = time.time()
    p = proposals(u)
    # only S1s whose blocking union is known (val/train: fold 0 + the covered training subsample; test: all)
    cov = union(u).select("s1_id").unique()
    n0 = p.height
    p = p.join(cov, on="s1_id", how="semi").with_columns(rb_s1n=pl.len().over("s1_id").cast(pl.Int16))
    print(f"{u}: proposals {n0:,} -> {p.height:,} on union-covered S1s", flush=True)
    p = p.join(s1ctx(u, p.select("s1_id").unique()), on="s1_id", how="left").with_columns(
        pl.col("s1_pp1", "s1_pp2").fill_null(0.0), pl.col("s1_nk").fill_null(0))
    print(f"{u}: proposals {p.height:,}  ({time.time()-t0:.0f}s)", flush=True)
    pairs = p.select(K)
    split = "test" if u.startswith("test_") else "train"
    f = s1text.test_feats(pairs, u[5:]) if split == "test" else s1text.val_feats(pairs)
    print("s1text done", flush=True)
    g = f4feats.build(pairs, split)
    g = f4feats.add_anum(g, split)
    g = f4feats.add_extra(g, split)
    g = f4feats.add_df(g, split)
    print("f4 done", flush=True)
    z = fuzzy(pairs, split)
    print(f"fuzzy done ({time.time()-t0:.0f}s)", flush=True)
    out = p.join(f, on=K, how="left").join(g, on=K, how="left").join(z, on=K, how="left")
    assert out.height == p.height
    out.write_parquet(O + f"pf_{u}.parquet")
    print(u, "written", out.shape, f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
