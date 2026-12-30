"""Exact fold-0 evaluation of the teammate's decision layer, standalone (no rapidfuzz / sparse_dot_topn needed).

The scoring code below is copied VERBATIM from their src/baseline_v0.py (GRID, entity_arrays, grid_f, best_policies,
apply_policy, exact_score, MIX) and src/scorer.py (per_entity_f05); the tune / held-out protocol follows
src/v1/run_stage2.py (tune on sub {0,1}, apply to sub {2,3}).  Entities = val_split role == 'val' (fold 0, universes
US_A / US_B / IN); truth = train_gt_pairs of those entities.

  python fold0.py <scores.parquet> [--col p]     # s1_id, rec_id, y, <col>: tuned + held-out macro F0.5, test-mix
"""
from __future__ import annotations

import sys

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from paths import GT, SPLIT  # noqa: E402

# ------------------------------------------------------------------ verbatim: src/scorer.py
def per_entity_f05(pred: pl.DataFrame, truth: pl.DataFrame, s1_ids: pl.Series | pl.DataFrame) -> pl.DataFrame:
    ids = (s1_ids.to_frame("s1_id") if isinstance(s1_ids, pl.Series) else s1_ids.select("s1_id")).unique()
    pred = pred.select("s1_id", "rec_id").unique().join(ids, on="s1_id", how="semi")
    truth = truth.select("s1_id", "rec_id").unique().join(ids, on="s1_id", how="semi")
    t = truth.group_by("s1_id").len("t")
    p = pred.group_by("s1_id").len("p")
    k = pred.join(truth, on=["s1_id", "rec_id"], how="inner").group_by("s1_id").len("k")
    df = (
        ids.join(t, on="s1_id", how="left").join(p, on="s1_id", how="left").join(k, on="s1_id", how="left")
        .with_columns(pl.col("t", "p", "k").fill_null(0).cast(pl.Int64))
    )
    return df.with_columns(
        f=pl.when(pl.col("t") == 0)
        .then((pl.col("p") == 0).cast(pl.Float64))
        .when(pl.col("k") == 0)
        .then(0.0)
        .otherwise(5 * pl.col("k") / (pl.col("t") + 4 * pl.col("p")))
    )


# ------------------------------------------------------------------ verbatim: src/baseline_v0.py
GRID = np.round(np.arange(0.02, 0.9901, 0.01), 2)
MIX = {"US": 0.45, "India": 0.55}


def entity_arrays(pairs: pl.DataFrame, ents: pl.DataFrame) -> dict:
    e = ents.select("s1_id", "t").with_row_index("e")
    x = (pairs.select("s1_id", "p", "y").join(e.select("s1_id", "e"), on="s1_id", how="inner")
         .sort(["e", "p"], descending=[False, True]).with_columns(rk=pl.int_range(pl.len()).over("e")))
    top = x.filter(pl.col("rk") == 0)
    ext = x.filter(pl.col("rk") > 0)
    n = e.height
    top1p = np.full(n, -1.0)
    top1y = np.zeros(n)
    top1p[top["e"].to_numpy()] = top["p"].to_numpy()
    top1y[top["e"].to_numpy()] = top["y"].to_numpy()
    return dict(n=n, t=e["t"].to_numpy().astype(np.float64), top1p=top1p, top1y=top1y,
                ext_e=ext["e"].to_numpy().astype(np.int64), ext_p=ext["p"].to_numpy(),
                ext_y=ext["y"].to_numpy().astype(np.float64))


def grid_f(a: dict, grid=GRID) -> np.ndarray:
    n, G = a["n"], len(grid)
    b = np.searchsorted(grid, a["ext_p"], side="right")
    flat = a["ext_e"] * (G + 1) + b
    Mp = np.bincount(flat, minlength=n * (G + 1)).reshape(n, G + 1).astype(np.float32)
    Mk = np.bincount(flat, weights=a["ext_y"], minlength=n * (G + 1)).reshape(n, G + 1).astype(np.float32)
    cp = np.cumsum(Mp[:, ::-1], axis=1)[:, ::-1][:, 1:]
    ck = np.cumsum(Mk[:, ::-1], axis=1)[:, ::-1][:, 1:]
    del Mp, Mk
    t = a["t"][:, None].astype(np.float32)
    R = np.where(t > 0, 5.0 * (a["top1y"][:, None].astype(np.float32) + ck) / (t + 4.0 * (1.0 + cp)), 0.0)
    del cp, ck
    bt = np.searchsorted(grid, a["top1p"], side="right")
    OH = sp.csr_matrix((np.ones(n), (bt, np.arange(n))), shape=(G + 1, n))
    S = np.asarray(OH @ R.astype(np.float64))
    gated = np.cumsum(S[::-1], axis=0)[::-1][1:]
    sing = (a["t"] == 0)
    sing_by_b = np.bincount(bt, weights=sing.astype(float), minlength=G + 1)
    sing_clean = np.cumsum(sing_by_b)[:G]
    return (gated + sing_clean[:, None]) / n


def best_policies(F: np.ndarray, grid=GRID) -> dict:
    i, j = np.unravel_index(np.argmax(F), F.shape)
    d = np.diag(F)
    g = int(np.argmax(d))
    return dict(tau1=float(grid[i]), tau2=float(grid[j]), f_two_grid=float(F[i, j]), tau=float(grid[g]),
                f_global_grid=float(d[g]))


def apply_policy(pairs: pl.DataFrame, tau1: float, tau2: float) -> pl.DataFrame:
    x = pairs.select("s1_id", "rec_id", "p").sort(["s1_id", "p"], descending=[False, True]) \
        .with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
    gate = x.filter((pl.col("rk") == 0) & (pl.col("p") >= tau1)).select("s1_id")
    return (x.join(gate, on="s1_id", how="semi").filter((pl.col("rk") == 0) | (pl.col("p") >= tau2))
            .select("s1_id", "rec_id"))


def exact_score(pairs: pl.DataFrame, ents: pl.DataFrame, truth: pl.DataFrame, tau1: float, tau2: float):
    pred = apply_policy(pairs, tau1, tau2)
    pe = per_entity_f05(pred, truth, ents.select("s1_id"))
    return float(pe["f"].mean()), pe


# ------------------------------------------------------------------ protocol (src/v1/run_stage2.py tune / heldout_half)
def load_ents(sub: list[int] | None = None) -> pl.DataFrame:
    e = pl.read_parquet(SPLIT, columns=["s1_id", "universe", "country", "sub", "t", "role"]).filter(pl.col("role") == "val")
    if sub is not None:
        e = e.filter(pl.col("sub").is_in(sub))
    return e.select("s1_id", "universe", "country", "sub", "t")


def load_truth(ents: pl.DataFrame) -> pl.DataFrame:
    return pl.read_parquet(GT, columns=["s1_id", "rec_id"]).join(ents.select("s1_id"), on="s1_id", how="semi")


def tune(pairs: pl.DataFrame, ents: pl.DataFrame, truth: pl.DataFrame, fixed: dict | None = None) -> dict:
    """Per-country two-tau tuning on the grid (or fixed taus) + exact scores; mix = 0.45 US + 0.55 India."""
    res = {"country": {}}
    for c in MIX:
        e = ents.filter(pl.col("country") == c)
        pr = pairs.join(e.select("s1_id"), on="s1_id", how="semi")
        bp = best_policies(grid_f(entity_arrays(pr, e))) if fixed is None else dict(fixed[c])
        bp["f_two"], _ = exact_score(pr, e, truth, bp["tau1"], bp["tau2"])
        res["country"][c] = bp
    res["mix"] = sum(MIX[c] * res["country"][c]["f_two"] for c in MIX)
    return res


def heldout(pairs: pl.DataFrame, truth: pl.DataFrame) -> dict:
    ea, eb = load_ents([0, 1]), load_ents([2, 3])
    ra = tune(pairs.join(ea.select("s1_id"), on="s1_id", how="semi"), ea, truth)
    fixed = {c: dict(tau1=ra["country"][c]["tau1"], tau2=ra["country"][c]["tau2"]) for c in MIX}
    pb = pairs.join(eb.select("s1_id"), on="s1_id", how="semi")
    return dict(tuned_sub01=ra["mix"], applied_sub23=tune(pb, eb, truth, fixed)["mix"],
                retuned_sub23=tune(pb, eb, truth)["mix"])


def report(pairs: pl.DataFrame, label: str) -> dict:
    ents = load_ents()
    truth = load_truth(ents)
    pairs = pairs.join(ents.select("s1_id"), on="s1_id", how="semi")
    r = tune(pairs, ents, truth)
    h = heldout(pairs, truth)
    cs = "  ".join(f"{c} {r['country'][c]['f_two']:.5f} (tau {r['country'][c]['tau1']:.2f}/{r['country'][c]['tau2']:.2f})"
                   for c in MIX)
    print(f"[{label}] mix {r['mix']:.5f} | {cs} | held-out: tuned01 {h['tuned_sub01']:.5f} "
          f"applied23 {h['applied_sub23']:.5f} retuned23 {h['retuned_sub23']:.5f}")
    return dict(r, heldout=h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--col", default="p")
    a = ap.parse_args()
    df = pl.read_parquet(a.scores)
    report(df.select("s1_id", "rec_id", pl.col("y").cast(pl.Int8), pl.col(a.col).cast(pl.Float64).alias("p")), a.scores)
