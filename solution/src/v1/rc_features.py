"""Record-competition (rc) features for stage 2 + the val evaluator with a claimant-thinned one-owner.

Why: a record can be a candidate of several S1 queries.  If another S1 claims the same record with a high stage-1 p,
the record is less likely to belong to this S1 (the generator gives each record one owner).  Stage 2 of v1.1 sees only
the query's own candidates; the rc features add the record's side of the contest (label-free, from stage-1 p only).

Claimant pool (who competes for a record):
  every kept pair (after the t03 pruner, i.e. exactly the pairs stage 1 scores) of every S1 of the same universe
  (val / training) or the same country (test), with its STAGE-1 p:
    training queries  out-of-fold p (op dir oof.parquet; fold model k scored fold k)
    val queries       full-model p (op dir valpred.parquet, or valpred_bag.parquet for a bagged stage 1)
    test queries      full-model p1 of ALL test S1 of the country (op dir pred_test_<ctry>.parquet, or bag/)
  No label enters the pool.  Fold 0 is never used to fit anything but the two thresholds.

Thinning (the robust version, eda_outputs/09_next_ideas.md §2): val universes have ~30-40% denser contests than test
(other claimants per row, crit_pipe3/m1+m3).  A thinned pool drops a hash-selected share of the TRAINING queries from
the pool (their own rows stay usable; val queries are never dropped):
    keep(s1) <=> hash(s1_id, seed) % 1000 >= round(frac * 1000)          (polars Expr.hash, deterministic)
  training rows: frac 0.30 (the stage-2 model learns test-like contest densities)
  val evaluation: frac 0.00 / 0.30 / 0.50 with the same eval seed (3, = crit_pipe3)

Features of a row (s1, r) with self stage-1 p (all SELF-EXCLUDING; a row whose query is thinned out of the pool is
simply not among the claimants):
  rc_max_oth   max stage-1 p of the OTHER claimants of r (0 if none)
  rc_gap       p - rc_max_oth
  rc_n_oth     number of other claimants of r
  rc_n05_oth   other claimants with p >= 0.5
  rc_n001_oth  other claimants with p >= 0.01
(= cdx/d7a_rcfeat.py + crit_pipe3/m2_thin.py `rcfeat`, which assumed self in the pool; identical at frac 0.)
"""
from __future__ import annotations

import numpy as np
import polars as pl

K = ["s1_id", "rec_id"]
RC_FEATS = ["rc_max_oth", "rc_gap", "rc_n_oth", "rc_n05_oth", "rc_n001_oth"]
MIX = {"US": 0.45, "India": 0.55}
EVAL_SEED = 3
TRAIN_THIN = 0.30
TRAIN_SEEDS = {0: 7, 1: 11}          # stage-2 seed -> training-pool thinning hash seed


# ---------------------------------------------------------------------------------------------------------------------
# pool + features
# ---------------------------------------------------------------------------------------------------------------------
def thin_keep(ids: pl.DataFrame, frac: float, seed: int) -> pl.DataFrame:
    """ids: frame with s1_id (unique) -> the kept s1_ids."""
    ids = ids.select("s1_id").unique()
    if frac <= 0:
        return ids
    return ids.filter((pl.col("s1_id").hash(seed) % 1000) >= int(round(frac * 1000)))


def rc_group(pool: pl.DataFrame) -> pl.DataFrame:
    """pool: universe, s1_id, rec_id, p (Float64) -> per (universe, rec_id): top-2 p, top s1, counts."""
    return (pool.sort("p", descending=True).group_by("universe", "rec_id")
            .agg(c_p=pl.col("p").head(2), c_top=pl.col("s1_id").first(), c_n=pl.len().cast(pl.Int32),
                 c_n05=(pl.col("p") >= 0.5).sum().cast(pl.Int32), c_n001=(pl.col("p") >= 0.01).sum().cast(pl.Int32)))


def rc_features(rows: pl.DataFrame, pool: pl.DataFrame, g: pl.DataFrame | None = None) -> pl.DataFrame:
    """rows: universe, s1_id, rec_id, p (self stage-1 p) -> s1_id, rec_id + RC_FEATS (row order kept)."""
    g = rc_group(pool) if g is None else g
    me = pool.select("universe", "s1_id", "rec_id", p_pool="p")
    x = (rows.select("universe", "s1_id", "rec_id", pl.col("p").cast(pl.Float64))
         .join(g, on=["universe", "rec_id"], how="left", maintain_order="left")
         .join(me, on=["universe", "s1_id", "rec_id"], how="left", maintain_order="left"))
    inn = pl.col("p_pool").is_not_null()
    return x.select(
        *K,
        rc_max_oth=pl.when(inn & (pl.col("c_top") == pl.col("s1_id"))).then(pl.col("c_p").list.get(1, null_on_oob=True))
        .otherwise(pl.col("c_p").list.first()).fill_null(0.0).cast(pl.Float32),
        rc_n_oth=(pl.col("c_n").fill_null(0) - inn.cast(pl.Int32)).cast(pl.Int16),
        rc_n05_oth=(pl.col("c_n05").fill_null(0) - (inn & (pl.col("p_pool") >= 0.5)).fill_null(False).cast(pl.Int32))
        .cast(pl.Int16),
        rc_n001_oth=(pl.col("c_n001").fill_null(0) - (inn & (pl.col("p_pool") >= 0.01)).fill_null(False)
                     .cast(pl.Int32)).cast(pl.Int16),
        _p=pl.col("p"),
    ).with_columns(rc_gap=(pl.col("_p") - pl.col("rc_max_oth").cast(pl.Float64)).cast(pl.Float32)).select(*K, *RC_FEATS)


def val_pool(oof: pl.DataFrame, vp: pl.DataFrame, frac: float, seed: int) -> pl.DataFrame:
    """oof / vp: s1_id, rec_id, universe, p.  Training queries thinned, val queries all kept."""
    keep = thin_keep(oof.select("s1_id"), frac, seed)
    tr = oof if frac <= 0 else oof.join(keep, on="s1_id", how="semi")
    return pl.concat([tr.select("universe", *K, pl.col("p").cast(pl.Float64)),
                      vp.select("universe", *K, pl.col("p").cast(pl.Float64))])


# ---------------------------------------------------------------------------------------------------------------------
# evaluator: two-tau per country (tuned with baseline_v0's grid), exact scorer, one-owner vs all universe claimants
# ---------------------------------------------------------------------------------------------------------------------
def two_tau(x: pl.DataFrame, taus: dict) -> pl.DataFrame:
    """x: s1_id, rec_id, universe, country, p -> predicted rows (s1_id, rec_id, universe, p); = make_variant.two_tau
    (rank by p desc, rec_id asc) with per-country thresholds."""
    x = x.sort(["s1_id", "p", "rec_id"], descending=[False, True, False]).with_columns(
        rk=pl.int_range(pl.len()).over("s1_id"), p0=pl.col("p").first().over("s1_id"))
    out = []
    for c, (t1, t2) in taus.items():
        y = x.filter(pl.col("country") == c)
        out.append(y.filter((pl.col("p0") >= t1) & ((pl.col("rk") == 0) | (pl.col("p") >= t2))))
    return pl.concat(out).select(*K, "universe", "p")


def one_owner(pred: pl.DataFrame, claims: pl.DataFrame | None) -> pl.DataFrame:
    """pred: s1_id, rec_id, universe, p (val predictions); claims: universe, rec_id, p (predicted pairs of the other
    claimant queries).  A val pair survives iff its p is the max over every prediction on (universe, rec_id)
    (= make_variant.one_owner over all S1 of the universe; ties keep all).  = crit_usin2/c1_rescore exact_oo_all."""
    a = pred.select(*K, "universe", "p", v=pl.lit(True))
    if claims is not None:
        a = pl.concat([a, claims.select(s1_id=pl.lit(None, pl.String), rec_id=pl.col("rec_id"),
                                        universe=pl.col("universe"), p=pl.col("p").cast(pl.Float64),
                                        v=pl.lit(False))])
    return a.filter((pl.col("p") == pl.col("p").max().over("universe", "rec_id")) & pl.col("v")).select(*K)


class Evaluator:
    def __init__(self, ents: pl.DataFrame, truth: pl.DataFrame, oof: pl.DataFrame, claim_taus: dict):
        """ents: s1_id, universe, country, sub, t (val fold 0); truth: s1_id, rec_id; oof: s1_id, rec_id, universe,
        country, p (training queries' OOF stage-1 p); claim_taus: thresholds turning OOF p into claims (the base op's
        production taus; the same for every arm)."""
        self.E, self.truth, self.oof, self.claim_taus = ents, truth, oof, claim_taus
        self._claims: dict = {}

    def claims(self, frac: float, seed: int = EVAL_SEED) -> pl.DataFrame:
        key = (round(frac, 3), seed)
        if key not in self._claims:
            keep = thin_keep(self.oof.select("s1_id"), frac, seed)
            o = self.oof if frac <= 0 else self.oof.join(keep, on="s1_id", how="semi")
            self._claims[key] = two_tau(o.select(*K, "universe", "country", pl.col("p").cast(pl.Float64)),
                                        self.claim_taus).select("universe", "rec_id", "p")
        return self._claims[key]

    def tune(self, pairs: pl.DataFrame, subs=None) -> dict:
        import src.baseline_v0 as B0
        taus = {}
        for c in MIX:
            e = self.E.filter(pl.col("country") == c)
            if subs is not None:
                e = e.filter(pl.col("sub").is_in(list(subs)))
            a = B0.entity_arrays(pairs.join(e.select("s1_id"), on="s1_id", how="semi"), e)
            bp = B0.best_policies(B0.grid_f(a))
            taus[c] = (bp["tau1"], bp["tau2"])
        return taus

    def score(self, pred: pl.DataFrame, ents: pl.DataFrame | None = None) -> dict:
        from src.scorer import per_entity_f05
        e = self.E if ents is None else ents
        d = per_entity_f05(pred.select(*K), self.truth, e.select("s1_id")).join(
            e.select("s1_id", "universe", "country"), on="s1_id")
        out = {c: float(v) for c, v in d.group_by("country").agg(pl.col("f").mean()).iter_rows()}
        out.update({u: float(v) for u, v in d.group_by("universe").agg(pl.col("f").mean()).iter_rows()})
        out["mix"] = sum(MIX[c] * out[c] for c in MIX if c in out)
        out["npred"] = pred.height
        return out

    def meta(self, pairs: pl.DataFrame) -> pl.DataFrame:
        return pairs.join(self.E.select("s1_id", "universe", "country"), on="s1_id", how="inner")

    def decide(self, pairs: pl.DataFrame, taus: dict, frac: float | None, ents: pl.DataFrame | None = None):
        x = self.meta(pairs)
        if ents is not None:
            x = x.join(ents.select("s1_id"), on="s1_id", how="semi")
        pred = two_tau(x, taus)
        return pred if frac is None else one_owner(pred, self.claims(frac))

    def fixed(self, pairs: pl.DataFrame, taus: dict, frac: float | None) -> dict:
        """score with thresholds fixed; frac None = no one-owner, else one-owner vs claimants thinned by frac."""
        return self.score(self.decide(pairs, taus, frac))

    def heldout(self, pairs: pl.DataFrame, frac: float | None) -> dict:
        """tune on sub {0,1} -> apply to {2,3}, tune on {2,3} -> apply to {0,1}; one-owner over the union."""
        e01 = self.E.filter(pl.col("sub").is_in([0, 1]))
        e23 = self.E.filter(pl.col("sub").is_in([2, 3]))
        t01, t23 = self.tune(pairs, (0, 1)), self.tune(pairs, (2, 3))
        x = self.meta(pairs)
        pred = pl.concat([two_tau(x.join(e23.select("s1_id"), on="s1_id", how="semi"), t01),
                          two_tau(x.join(e01.select("s1_id"), on="s1_id", how="semi"), t23)])
        if frac is not None:
            pred = one_owner(pred, self.claims(frac))
        out = self.score(pred)
        out["dir_01to23"] = self.score(pred, e23)["mix"]
        out["dir_23to01"] = self.score(pred, e01)["mix"]
        out["taus_01"], out["taus_23"] = {k: list(v) for k, v in t01.items()}, {k: list(v) for k, v in t23.items()}
        return out


def final_scores(vp: pl.DataFrame, s2p: pl.DataFrame, col: str = "p2") -> pl.DataFrame:
    """= baseline_v1.l3_scores: stage-2 p where rescored, stage-1 p * 1e-3 elsewhere."""
    rest = vp.join(s2p.select(*K), on=K, how="anti").with_columns(p=pl.col("p") * 1e-3)
    return pl.concat([s2p.select(*K, "y", pl.col(col).cast(pl.Float64).alias("p")),
                      rest.select(*K, "y", pl.col("p").cast(pl.Float64))])


def delta(a: dict, b: dict, keys=("mix", "US", "India", "US_A", "US_B", "IN")) -> dict:
    return {k: a[k] - b[k] for k in keys if k in a and k in b}


def np_stats(x) -> str:
    x = np.asarray(x)
    return f"n={x.size} mean={x.mean():.4f} min={x.min():.4f} max={x.max():.4f}"
