"""BM_B step 2c (hk_feats.py = fz_feats.py for the rare-house-token proposals hkb_<u> of hk_block.py; also excludes every
fuzzy-name proposal fz/pf_<u>; features hk_* instead of fz_*; writes to hk/).
BM_B step 2: fuzzy-name proposals + label-free features (identical code for val/train universes and test countries).

Proposals = fz_block rows (empty-address record -> fuzzy top-KEEP S1) that are NOT in the blocking union and NOT among
BM_A's reverse-blocking proposals (BM_A/v2 pf_<u>, all of them, so the two proposal sets are disjoint), on S1s whose
union is known (val/train: fold 0 + covered training subsample; test: all).
Features: fz_* (fuzzy/tfidf rank context), fz_s1n (# proposals of the S1), S1 pre-pruner context (as BM_A),
s1text universe counts, f4feats (build + anum + extra + df), recovery/B1 fuzzy() sims.
  python fz_feats.py IN|US_A|US_B|test_US|test_India   -> pf_<u>.parquet in FZ_OUT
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
O = os.environ.get("HK_OUT", _TM_ROOT + "/bmiss/BM_B/hk/")
FZD = _TM_ROOT + "/bmiss/BM_B/fz/"
BMA = _TM_ROOT + "/bmiss/BM_A/v2/"
K = ["s1_id", "rec_id"]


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
    p = pl.read_parquet(FZD + f"hkb_{u}.parquet")
    n0 = p.height
    un = union(u)
    p = p.join(un, on=K, how="anti")
    n1 = p.height
    p = p.join(pl.read_parquet(BMA + f"pf_{u}.parquet", columns=K), on=K, how="anti")
    p = p.join(pl.read_parquet(FZD + f"pf_{u}.parquet", columns=K), on=K, how="anti")
    n2 = p.height
    cov = un.select("s1_id").unique()
    p = p.join(cov, on="s1_id", how="semi").with_columns(hk_s1n=pl.len().over("s1_id").cast(pl.Int16))
    print(f"{u}: house-token rows {n0:,} -> not in union {n1:,} -> not BM_A/fz proposal {n2:,} -> covered S1s {p.height:,}", flush=True)
    p = p.join(s1ctx(u, p.select("s1_id").unique()), on="s1_id", how="left").with_columns(
        pl.col("s1_pp1", "s1_pp2").fill_null(0.0), pl.col("s1_nk").fill_null(0))
    pairs = p.select(K)
    split = "test" if u.startswith("test_") else "train"
    f = s1text.test_feats(pairs, u[5:]) if split == "test" else s1text.val_feats(pairs)
    g = f4feats.build(pairs, split)
    g = f4feats.add_anum(g, split)
    g = f4feats.add_extra(g, split)
    g = f4feats.add_df(g, split)
    z = fuzzy(pairs, split)
    out = p.join(f, on=K, how="left").join(g, on=K, how="left").join(z, on=K, how="left")
    assert out.height == p.height
    out.write_parquet(O + f"pf_{u}.parquet")
    print(u, "written", out.shape, f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
