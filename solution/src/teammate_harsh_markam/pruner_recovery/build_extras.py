"""B1 step 1: extras = blocking union minus kept set, pp >= 0.003 (the test pp file's floor), + pp context computed ONLY
from the rows the test pp file contains (pairs with pp >= 0.003 plus every kept pair).  Union size from the full union.

Context (identical definition on train / val / test; only pp + kept flags, no labels, no teammate p):
  n_union   : # pairs of the S1 in the FULL blocking union (val/train: pp_<un> rows; test: cand_test_<c> rows)
  n_kept, pp_top1, pp_kmin, pp_ksum, n_kept_same, pp_kmax_same, pp_kmax_oth : kept-set / top-1 based (always in the file)
  pp_top2   : 2nd highest pp among the visible rows, 0.0 if none (true value < 0.003 then)
  pp_usum   : sum of pp over the visible rows (pp >= 0.003 or kept)
  rk_ex, n_ex, n_ex_same, pp_rel : over the extras (pp >= 0.003, not kept)
  rk_pp     : rank of pp in the S1 over the full union, ties rec_id asc (= rank among visible rows for pp >= 0.003)
  -> extras_val.parquet, extras_tr.parquet
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os
os.environ.setdefault("POLARS_MAX_THREADS", "8")
import polars as pl

B = _TM_ROOT + "/ber_stage3/data/"
OUT = _TM_ROOT + "/recovery/B1/"
THR = 0.003
K = ["s1_id", "rec_id"]


def context(u: pl.DataFrame, nu: pl.DataFrame) -> pl.DataFrame:
    """u: VISIBLE pairs (pp >= THR or kept) with pp, rk_pp, kept (bool); nu: s1_id, n_union (full union size).
    Returns extras (not kept, pp >= THR) with context."""
    u = u.filter((pl.col("pp") >= THR) | pl.col("kept"))
    u = u.with_columns(src=pl.col("rec_id").str.starts_with("S3").cast(pl.Int8))
    g = u.group_by("s1_id").agg(
        n_kept=pl.col("kept").sum().cast(pl.Int16),
        pp_top1=pl.col("pp").max(),
        pp_top2=pl.col("pp").sort(descending=True).get(1, null_on_oob=True),
        pp_kmin=pl.col("pp").filter(pl.col("kept")).min(),
        pp_ksum=pl.col("pp").filter(pl.col("kept")).sum(),
        pp_usum=pl.col("pp").sum(),
    ).with_columns(pl.col("pp_top2").fill_null(0.0))
    g = g.join(nu, on="s1_id", how="left")
    assert g["n_union"].null_count() == 0
    gs = u.filter(pl.col("kept")).group_by("s1_id", "src").agg(n_kept_same=pl.len().cast(pl.Int16), pp_kmax_same=pl.col("pp").max())
    go = gs.select("s1_id", (1 - pl.col("src")).cast(pl.Int8).alias("src"), pl.col("pp_kmax_same").alias("pp_kmax_oth"))
    ex = u.filter(~pl.col("kept") & (pl.col("pp") >= THR)).drop("kept")
    ex = ex.with_columns(
        rk_ex=pl.col("pp").rank("ordinal", descending=True).over("s1_id").cast(pl.Int16),
        n_ex=pl.len().over("s1_id").cast(pl.Int16),
        n_ex_same=pl.len().over("s1_id", "src").cast(pl.Int16),
    )
    ex = (ex.join(g, on="s1_id", how="left").join(gs, on=["s1_id", "src"], how="left")
          .join(go, on=["s1_id", "src"], how="left")
          .with_columns(pl.col("n_kept_same").fill_null(0), pp_rel=pl.col("pp") / pl.col("pp_top1")))
    return ex


def union_sizes(u: pl.DataFrame) -> pl.DataFrame:
    return u.group_by("s1_id").agg(n_union=pl.len().cast(pl.Int16))


def main():
    spl = pl.read_parquet(B + "val_split_s1_ids.parquet", columns=["s1_id", "universe", "country", "sub", "t"])
    vs = pl.read_parquet(B + "op_ce2x_rc/val_scores.parquet", columns=K)
    tp = pl.read_parquet(B + "train_pairs.parquet", columns=K)
    vals, trs = [], []
    for un in ("US_A", "US_B", "IN"):
        u = pl.read_parquet(B + f"prepruner/pre_pruner_val_train/pp_{un}.parquet")
        # rk_pp check: rank by pp desc, ties rec_id asc (the test file's definition)
        chk = u.sort(["s1_id", "pp", "rec_id"], descending=[False, True, False]).with_columns(
            rk2=(pl.int_range(pl.len()).over("s1_id") + 1).cast(pl.Int16))
        nbad = chk.filter(pl.col("rk2") != pl.col("rk_pp")).height
        nbad3 = chk.filter((pl.col("rk2") != pl.col("rk_pp")) & (pl.col("pp") >= THR)).height
        print(un, "rk_pp != (pp desc, rec_id asc) rank:", nbad, "of", u.height, "| among pp>=THR:", nbad3, flush=True)
        del chk
        nu = union_sizes(u)
        u0 = u.filter(pl.col("fold") == 0).join(vs.with_columns(kept=pl.lit(True)), on=K, how="left") \
            .with_columns(pl.col("kept").fill_null(False))
        assert u0["kept"].sum() == vs.join(u0.select("s1_id").unique(), on="s1_id", how="semi").height
        vals.append(context(u0, nu))
        u1 = u.filter(pl.col("fold") > 0).join(tp.with_columns(kept=pl.lit(True)), on=K, how="left") \
            .with_columns(pl.col("kept").fill_null(False))
        trs.append(context(u1, nu))
        print(un, "val extras", vals[-1].height, "train extras", trs[-1].height, flush=True)
        del u, u0, u1
    v = pl.concat(vals).join(spl, on="s1_id", how="left")
    t = pl.concat(trs).join(spl, on="s1_id", how="left")
    assert v["universe"].null_count() == 0 and t["universe"].null_count() == 0
    v.write_parquet(OUT + "extras_val.parquet")
    t.write_parquet(OUT + "extras_tr.parquet")
    for nm, d in (("val", v), ("train", t)):
        print(nm, d.height, "pairs", d["y"].sum(), "true;", d.group_by("fold").agg(pl.len(), pl.col("y").sum()).sort("fold"))


if __name__ == "__main__":
    main()
