"""BM_A evaluator: baseline merged val table (kept p + recovery extras rn>=0.2 rp), two-tau per country + one-owner
within universe (record kept by its max-score S1; ties smallest s1_id).  Full view with fixed taus, held-out A
(tune taus on sub{0,1} [fold0 grid, two-tau], apply {2,3}) and held-out B (reverse)."""
from __future__ import annotations
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os, sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
sys.path.insert(0, _TM_ROOT + "/ber_stage3")
import numpy as np
import polars as pl
import fold0

D = _TM_ROOT + "/ber_stage3/data/"
B1 = _TM_ROOT + "/recovery/B1/"
K = ["s1_id", "rec_id"]
TAUS = {"US": (0.54, 0.78), "India": (0.48, 0.75)}
MIX = fold0.MIX


def baseline() -> pl.DataFrame:
    """s1_id, rec_id, universe, country, p, src (0 kept, 1 recovery extra)"""
    vs = pl.read_parquet(D + "op_ce2x_rc/val_scores.parquet", columns=K + ["universe", "country", "p"])
    rc = pl.read_parquet(B1 + "rp_val_ce_cv.parquet", columns=K + ["rp"])
    rn = pl.read_parquet(B1 + "rp_val_noce.parquet", columns=K + ["rp"]).rename({"rp": "rn"})
    ex = rc.join(rn, on=K, how="inner").filter(pl.col("rn") >= 0.2)
    spl = pl.read_parquet(D + "val_split_s1_ids.parquet", columns=["s1_id", "universe", "country"])
    ex = ex.join(spl, on="s1_id", how="left").select(K + ["universe", "country", pl.col("rp").alias("p")])
    assert ex.join(vs, on=K, how="semi").height == 0
    return pl.concat([vs.with_columns(src=pl.lit(0, pl.Int8)), ex.with_columns(src=pl.lit(1, pl.Int8))])


def two_tau(s, t1, t2):
    x = s.sort(["s1_id", "p", "rec_id"], descending=[False, True, False]).with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
    gate = x.filter((pl.col("rk") == 0) & (pl.col("p") >= t1)).select("s1_id")
    return x.join(gate, on="s1_id", how="semi").filter((pl.col("rk") == 0) | (pl.col("p") >= t2)).drop("rk")


def one_owner(pred):
    x = pred.filter(pl.col("p") == pl.col("p").max().over("universe", "rec_id"))
    return x.sort(["universe", "rec_id", "s1_id"]).unique(subset=["universe", "rec_id"], keep="first", maintain_order=True)


def predict(s: pl.DataFrame, taus: dict) -> pl.DataFrame:
    """two-tau per country then one-owner within universe over all given S1s."""
    parts = [two_tau(s.filter(pl.col("country") == c), *taus[c]) for c in MIX]
    return one_owner(pl.concat(parts))


_E = {}


def ents():
    if "e" not in _E:
        _E["e"] = fold0.load_ents()
        _E["t"] = fold0.load_truth(_E["e"])
    return _E["e"], _E["t"]


def per_s1(pred, e, truth):
    return fold0.per_entity_f05(pred.select(K), truth, e.select("s1_id")).join(e.select("s1_id", "country", "sub"), on="s1_id")


def mixf(pe):
    return sum(MIX[c] * pe.filter(pl.col("country") == c)["f"].mean() for c in MIX), \
        {c: pe.filter(pl.col("country") == c)["f"].mean() for c in MIX}


def tune_taus(s, sub):
    e, truth = ents()
    ea = e.filter(pl.col("sub").is_in(sub))
    r = fold0.tune(s.join(ea.select("s1_id"), on="s1_id", how="semi").select(K + ["p", "y"]), ea, truth)
    return {c: (r["country"][c]["tau1"], r["country"][c]["tau2"]) for c in MIX}


def evaluate(s: pl.DataFrame, label: str = "", verbose=True) -> dict:
    """s: s1_id, rec_id, universe, country, p  (fold-0 S1s)."""
    e, truth = ents()
    s = s.join(e.select("s1_id"), on="s1_id", how="semi")
    if "y" not in s.columns:
        s = s.join(truth.with_columns(y=pl.lit(1, pl.Int8)), on=K, how="left").with_columns(pl.col("y").fill_null(0))
    pe = per_s1(predict(s, TAUS), e, truth)
    full, fc = mixf(pe)
    ta = tune_taus(s, [0, 1]); tb = tune_taus(s, [2, 3])
    pa = per_s1(predict(s, ta), e, truth); pb = per_s1(predict(s, tb), e, truth)
    A, Ac = mixf(pa.filter(pl.col("sub").is_in([2, 3])))
    Bh, Bc = mixf(pb.filter(pl.col("sub").is_in([0, 1])))
    # fixed-taus halves
    fA, _ = mixf(pe.filter(pl.col("sub").is_in([2, 3])))
    fB, _ = mixf(pe.filter(pl.col("sub").is_in([0, 1])))
    r = dict(full=full, full_c=fc, A=A, A_c=Ac, B=Bh, B_c=Bc, taus_A=ta, taus_B=tb, fixA=fA, fixB=fB)
    if verbose:
        print(f"[{label}] full {full:.6f} (US {fc['US']:.6f} IN {fc['India']:.6f}) | heldA {A:.6f} (US {Ac['US']:.6f} IN {Ac['India']:.6f}; taus {ta}) "
              f"| heldB {Bh:.6f} (US {Bc['US']:.6f} IN {Bc['India']:.6f}; taus {tb}) | fixed-tau sub23 {fA:.6f} sub01 {fB:.6f}", flush=True)
    return r


if __name__ == "__main__":
    evaluate(baseline(), "baseline")
